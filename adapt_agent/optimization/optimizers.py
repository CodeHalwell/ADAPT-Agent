"""Optimizers: search strategies that improve an agent against a golden dataset.

Every optimizer shares the same contract:

    result = optimizer.optimize(agent, train_dataset, val_dataset=None)

``agent`` may be an :class:`~adapt_agent.optimization.target.OptimizableAgent` or
anything :func:`~adapt_agent.optimization.target.wrap` accepts (a callable, a
single framework object, ...). The optimizer measures a baseline with the
:class:`~adapt_agent.optimization.evaluation.EvaluationHarness`, searches the
parameter space for a better configuration, and -- crucially -- **applies the
best configuration to the live agent in place** before returning, so the caller's
agent is actually improved. An :class:`OptimizationResult` records the baseline,
the best score, and the full trial history.

Candidate generation is delegated to *proposers* (see
:mod:`adapt_agent.optimization.proposers`), so the same optimizer optimizes
prompts, few-shot blocks, models, hyperparameters, routing knobs and tool
allow-lists -- including LLM-judge-driven prompt rewrites.

Strategies provided:

* :class:`GridSearchOptimizer` -- exhaustive over discrete candidate sets.
* :class:`RandomSearchOptimizer` -- random whole-space sampling.
* :class:`CoordinateAscentOptimizer` -- greedy per-parameter improvement; the
  flagship for prompt / few-shot optimization.
* :class:`BootstrapFewShotOptimizer` -- coordinate ascent restricted to few-shot.
* :class:`EvolutionaryOptimizer` -- population-based mutation + selection.
* :class:`PipelineOptimizer` -- run several optimizers in sequence.

What "better" means
-------------------

A candidate replaces the incumbent only on a **paired statistical test** over
per-row deltas (see :mod:`adapt_agent.optimization.significance`), never on a
bare comparison of two means: an agent that is right 70% of the time differs
from itself by 0.2 on ten rows about a third of the time. A target whose
per-row results change between two runs of the same configuration is detected
up front and every comparison is then re-measured ``repeats`` times, incumbent
and challenger interleaved. The final configuration is applied only when it
shows a gain on held-out rows (``val_dataset``, or an automatic split of a
large enough golden set), and :attr:`OptimizationResult.improved` is ``True``
only when that gain is significant -- with the delta, p-value, interval, row
count and repeats recorded alongside it.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import hashlib
import inspect
import json
import logging
import math
import queue
import random
import threading
import time
import types
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from adapt_agent._threads import on_worker_thread
from adapt_agent.exceptions import (
    BudgetExhaustedError,
    CheckpointMismatchError,
    ConfigApplyError,
    FatalEvaluationError,
    IncompleteEvaluationError,
    NoTunableParametersError,
    ParameterWriteError,
)
from adapt_agent.optimization.dataset import Example, GoldenDataset, stable
from adapt_agent.optimization.evaluation import (
    EvaluationHarness,
    EvaluationReport,
    ExampleResult,
    lowest_score,
    row_guard,
)
from adapt_agent.optimization.metrics import Metric, _MetricCache
from adapt_agent.optimization.parameters import Parameter, ParameterKind
from adapt_agent.optimization.proposers import (
    ProposalContext,
    Proposer,
    default_proposers,
    failure_record,
    proposers_for,
)
from adapt_agent.optimization.significance import (
    PairedComparison,
    compare_rows,
    mean_rows,
    min_detectable_effect,
    min_rows_for_margin,
    row_scores,
    rows_differ,
    selection_adjusted_min_detectable_effect,
    selection_adjusted_p_value,
    sign_flip_p_value,
    smallest_margin,
)
from adapt_agent.optimization.target import OptimizableAgent, wrap

logger = logging.getLogger(__name__)

_ResultT = TypeVar("_ResultT")


@dataclass
class Trial:
    """A single evaluated configuration in the optimization history.

    Attributes:
        complete: ``False`` when transient provider failures cost this trial
            some rows, so its ``score`` is a mean over a subset and is not
            comparable with any other.
        n_transient_errors: How many rows were dropped for transient failures.
        delta: Mean per-row delta against the incumbent this trial was
            compared with (``None`` when no per-row comparison was possible).
        p_value: One-sided p-value of that paired comparison.
        significant: Whether the paired comparison was significant (``None``:
            not assessed).
        n_rows: Rows the paired comparison covered.
        repeats: Measurements of this configuration averaged into ``score``.
        error: Why this candidate was never measured: its configuration could
            not be written to the agent (a setter raised or had no effect, a
            value was out of bounds). ``None`` for a measured trial. An errored
            trial has ``score=0.0``, ``complete=False`` and is never accepted;
            the score is a placeholder, not a measurement.
        constraint_violations: The ``constraints`` this trial broke
            (``"tokens 240 is not <= 1.5 x baseline 80"``). A trial that breaks
            one is never accepted, whatever it scored.
        compared_score: The trial's mean over the rows it was actually
            *compared* on, when that differs from ``score``: a few-shot block
            is never judged on the rows its demonstrations were copied from, so
            those rows are left out here. ``None`` when no rows were excluded.
            ``score`` stays the mean over every row, so it remains comparable
            across trials; this is the figure the accept/reject decision
            (``delta``) and population ranking used.
        n_excluded_rows: How many rows were left out of the comparison (see
            ``compared_score``).
        cost_usd: With ``objective="cost"``, what a run of this configuration
            cost on average (``None``: not known). :attr:`delta`,
            :attr:`p_value` and :attr:`significant` are then those of the test
            that its score is not worse than the untuned agent's by more than
            the margin.
    """

    config: dict[str, Any]
    score: float
    strategy: str
    accepted: bool = False
    metrics: dict[str, float] = field(default_factory=dict)
    complete: bool = True
    n_transient_errors: int = 0
    delta: float | None = None
    p_value: float | None = None
    significant: bool | None = None
    n_rows: int = 0
    repeats: int = 1
    error: str | None = None
    constraint_violations: list[str] = field(default_factory=list)
    compared_score: float | None = None
    n_excluded_rows: int = 0
    cost_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """A JSON-friendly record (live objects in ``config`` become a description).

        Built field by field: ``dataclasses.asdict`` deep-copies every value,
        and a candidate holding a live object -- a tool with a client, a lock
        -- cannot be copied at all.
        """
        data: dict[str, Any] = {
            f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.name != "config"
        }
        data["metrics"] = dict(self.metrics)
        data["constraint_violations"] = list(self.constraint_violations)
        return {"config": jsonable(self.config), **data}


#: Why a winner is not applied: in full, in a line, and whether only for lack of evidence.
_Refusal = tuple[str, str, bool]

#: Version of the exported-config layout (the ``_provenance`` block).
CONFIG_SCHEMA_VERSION = 1

#: The exported file's own metadata block: a tuned parameter by this name is described instead.
_PROVENANCE_KEY = "_provenance"


@dataclass
class OptimizationResult:
    """The outcome of an optimization run.

    Fields are appended, never inserted. This dataclass is public and
    positional construction is a supported call shape, so a field placed in
    the middle silently rebinds every argument after it: ``recommendations``
    was the eighth positional, and putting a flag in front of it once assigned
    the caller's list to a boolean and left the recommendations empty -- lost
    on serialisation, with no error raised.

    Args:
        best_config: The winning configuration (parameter name -> value).
        best_score: Primary-metric score of ``best_config``.
        baseline_score: Primary-metric score before optimization.
        baseline_config: Snapshot of the agent before optimization (for rollback).
        history: Every :class:`Trial` evaluated, in order.
        best_report: The :class:`EvaluationReport` for the winning configuration.
        validation_score: Score of ``best_config`` on a held-out set, if provided.
        recommendations: Advisory, human-readable suggestions gathered during the
            run (e.g. new tools/skills the judge proposes). These are never applied
            automatically -- the optimizer only *selects* among existing tools.
        validation_complete: Whether that score covered every held-out row.
            ``False`` when transient provider failures cost the validation pass
            some rows, so :attr:`validation_score` is a mean over a subset and
            is not comparable with :attr:`best_score`. ``True`` when there was
            no validation set at all -- there is nothing partial about not
            running.
        duration_seconds: Wall-clock seconds for the whole ``optimize`` call
            (baseline, search, and validation). ``0.0`` for a hand-built result
            never produced by a real run. Reported alongside the per-trial
            elapsed time in verbose logging (see :meth:`Optimizer._record`), so
            a long run's total cost is visible in the same place its progress
            was.
        validation_baseline_score: Score of the *untuned* agent on the same
            held-out set, when it was measured (the validation gate needs it);
            ``None`` when not measured.
        validation_rejected: ``True`` when the search found a configuration
            that beat the baseline on the training data but showed no gain over
            the baseline on the held-out set, so it was **not** applied. In
            that case ``best_config`` is empty, the agent is left as it was,
            and the discarded configuration is in ``rejected_config``. See
            :class:`Optimizer`'s ``validation_gate``.
        rejected_config: The configuration the final verdict discarded (on
            held-out data, or as not significant on the training rows; see
            ``rejected_reason``). Kept for inspection, never applied.
        significant: Whether the gain of ``best_config`` over the untuned agent
            passed the paired significance test (see
            :mod:`adapt_agent.optimization.significance`). ``None`` only on a
            hand-built result that carries no such evidence; a run always sets
            it. When ``False`` the result is not an improvement, whatever the
            two means say.
        delta: Mean per-row delta behind that verdict (tuned minus untuned).
        p_value: One-sided p-value of the paired test.
        ci_low: Lower end of the two-sided ``1 - 2 * alpha`` interval for
            :attr:`delta` (bootstrap): 90% at ``alpha=0.05``, the width that
            matches the one-sided test.
        ci_high: Upper end of that interval.
        n_rows: Rows the verdict was measured on.
        repeats: Measurements per configuration averaged into each row of the
            verdict.
        alpha: Significance level used.
        significance_basis: Which rows the verdict was measured on:
            ``"held_out"`` (the ``val_dataset``), ``"held_out_auto"`` (an
            automatic split of the golden set), or ``"training"`` (the rows the
            search selected on, which flatters the winner). Empty when nothing
            was compared.
        nondeterministic: The target's per-row results changed between two
            runs of the same configuration, so every comparison was re-measured
            ``repeats`` times.
        untuned_parameters: Parameters in this optimizer's search space that no
            trial ever varied (the budget ran out, or no candidate was
            produced). A warning names them too; they were left exactly as they
            were.
        rejected_reason: Why ``rejected_config`` was discarded, in one line
            (``""`` when nothing was).
        min_detectable_effect: The smallest mean gain the final check could
            have confirmed on its rows, for a pass/fail metric (see
            :func:`~adapt_agent.optimization.significance.min_detectable_effect`).
            A held-out set of 10 rows gives ``0.5``: nothing short of a 50-point
            gain can be confirmed there. ``None`` when nothing was compared or
            the rows are too few for any outcome to be significant.
        inconclusive: The final check found a positive gain that it could not
            confirm: the point estimate favours the tuned configuration but the
            test is not significant. Distinct from a check that found **no**
            gain. The configuration was not applied; it is in
            :attr:`rejected_config`.
        n_comparisons: Candidate configurations the search compared before the
            final check. On the training basis the winner's p-value is adjusted
            for having been selected among them (:attr:`p_value` is the
            adjusted one): picking the best of fifty candidates and testing it
            at 5% on the rows that picked it is a 35% false-positive rate, not
            5%. ``1`` on the held-out basis, where one configuration is tested
            once on rows the search never saw.
        alpha_corrected: The significance level the verdict actually used.
            :attr:`alpha` unless some candidates' per-row results were
            unavailable for the selection adjustment, in which case the level
            is divided to cover them.
        agent_calls: Calls made to the agent over the whole run, retries
            included.
        usage: Token usage / cost summed over every evaluation of the run, as
            reported by the agent's results and by a provider-backed judge
            (``judge_*`` keys). Empty when nothing reported usage.
        budget_exhausted: Which run budget stopped the search early
            (``max_agent_calls``, ``max_seconds``, ``max_tokens`` or
            ``max_cost``, with the figures), or ``""`` when none did. The final
            check still ran on what was found.
        interrupted: Set on the partial result attached to an exception that
            interrupted the run (``exc.partial_result``): the exception's class
            name. ``""`` for a run that finished.
        restore_failed: ``True`` on a partial result when the agent could not
            be put back to :attr:`baseline_config` after the interruption (a
            setter raised). The live agent may then still hold a candidate
            configuration.
        baseline_rows: What the baseline pass (the untuned agent on the search
            rows) ran into: ``baseline_rows`` rows were run; on
            ``baseline_errors`` of them the agent raised (scored 0), and
            ``baseline_transient_errors`` more were dropped as transient
            provider failures. ``baseline_first_error`` is the first error
            message, ``""`` when there was none. All zero / empty when the run
            stopped before its baseline. See :attr:`baseline_failed`.
        baseline_errors: See ``baseline_rows``.
        baseline_transient_errors: See ``baseline_rows``.
        baseline_first_error: See ``baseline_rows``.
        baseline_fingerprint: ``{parameter: short hash}`` of the untuned agent's
            exportable values. Exported with the config so a later ``apply``
            can tell that the agent it is applied to is not the one that was
            tuned.
        cv_folds: Folds of the cross-validated check (``verify="cv"``); ``0``
            otherwise.
        cv_agreement: Share of those folds whose own search arrived at the
            configuration that was applied. Low agreement with a significant
            pooled gain means the *search* reliably finds something better, but
            not the same thing twice.
        min_detectable_effect_adjusted: :attr:`min_detectable_effect` after the
            selection adjustment: the smallest mean gain the final check could
            have confirmed for a winner picked as the best of
            :attr:`n_comparisons` candidates on the rows that picked it (see
            :func:`~adapt_agent.optimization.significance.selection_adjusted_min_detectable_effect`).
            Equal to :attr:`min_detectable_effect` when one configuration was
            tested once (any held-out basis, a single candidate); larger
            on the training basis, the more candidates were compared. ``None``
            when nothing was compared, or when no gain at all could have been
            confirmed beside that many candidates.
        objective: What the run searched for: ``"score"``, or ``"cost"`` (a
            cheaper configuration whose score holds; see :class:`Optimizer`).
            With ``"cost"``, :attr:`p_value` is that of the test that the score
            is not worse by more than :attr:`margin`, :attr:`significant` also
            takes a saving larger than chance would give
            (:attr:`cost_p_value`), and there is no ``min_detectable_effect``.
        margin: The margin of that test; ``None`` for ``"score"``.
        baseline_cost: With ``objective="cost"``, the mean cost in USD of a run
            of the untuned agent on the training rows.
        best_cost: That of :attr:`best_config`, on the same rows.
        validation_baseline_cost: As :attr:`baseline_cost`, on the held-out rows.
        validation_cost: As :attr:`best_cost`, on the held-out rows.
        cost_p_value: With ``objective="cost"``, the one-sided p-value of the
            paired test that a run of the winner costs less than one of the
            untuned agent, on the rows the verdict was reached on (corrected
            for :attr:`n_comparisons` when those picked the winner).
    """

    best_config: dict[str, Any]
    best_score: float
    baseline_score: float
    baseline_config: dict[str, Any] = field(default_factory=dict)
    history: list[Trial] = field(default_factory=list)
    best_report: EvaluationReport | None = None
    validation_score: float | None = None
    recommendations: list[str] = field(default_factory=list)

    # -- fields added after 0.3.0 (appended, never inserted: see the docstring)
    validation_complete: bool = True
    duration_seconds: float = 0.0
    validation_baseline_score: float | None = None
    validation_rejected: bool = False
    rejected_config: dict[str, Any] = field(default_factory=dict)
    significant: bool | None = None
    delta: float | None = None
    p_value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n_rows: int = 0
    repeats: int = 1
    alpha: float | None = None
    significance_basis: str = ""
    nondeterministic: bool = False
    untuned_parameters: list[str] = field(default_factory=list)
    rejected_reason: str = ""

    # -- fields added in 0.7.0 ----------------------------------------------
    min_detectable_effect: float | None = None
    inconclusive: bool = False
    n_comparisons: int = 1
    alpha_corrected: float | None = None
    agent_calls: int = 0
    usage: dict[str, float] = field(default_factory=dict)
    budget_exhausted: str = ""
    interrupted: str = ""
    restore_failed: bool = False
    baseline_rows: int = 0
    baseline_errors: int = 0
    baseline_transient_errors: int = 0
    baseline_first_error: str = ""
    baseline_fingerprint: dict[str, str] = field(default_factory=dict)
    cv_folds: int = 0
    cv_agreement: float | None = None

    # -- fields added after 0.7.0 --------------------------------------------
    min_detectable_effect_adjusted: float | None = None

    # -- fields added after 0.9.0 --------------------------------------------
    objective: str = "score"
    margin: float | None = None
    baseline_cost: float | None = None
    best_cost: float | None = None
    validation_baseline_cost: float | None = None
    validation_cost: float | None = None

    # -- fields added after 0.10.0 -------------------------------------------
    cost_p_value: float | None = None

    @property
    def verified(self) -> bool:
        """``True`` only for a significant gain on rows the search never saw.

        A significant gain on the *training* basis (``significance_basis ==
        "training"``) has been corrected for the number of candidates tried,
        which rules out a lucky pick -- but not a candidate fitted to those
        very rows (an LLM-rewritten prompt that learned their answers). Only a
        held-out check rules that out.
        """
        return bool(self.significant) and self.significance_basis.startswith("held_out")

    @property
    def baseline_failed(self) -> bool:
        """Whether the baseline measured nothing: every one of its rows errored.

        Either the agent raised on each row (:attr:`baseline_errors` equals
        :attr:`baseline_rows` -- usually a broken agent or a bad key; see
        :attr:`baseline_first_error`) or every row was lost one way or the
        other. There is then no score to improve on.
        """
        return (
            self.baseline_rows > 0
            and self.baseline_errors + self.baseline_transient_errors >= self.baseline_rows
        )

    @property
    def headline_improvement(self) -> float:
        """The gain to quote: held-out when there was a held-out check.

        :attr:`improvement` is measured on the rows that selected the winner
        and is biased upwards by that selection. When the verdict was reached
        on held-out rows, :attr:`delta` is the unbiased figure and is returned
        here; otherwise this is :attr:`improvement`.
        """
        if self.validation_rejected or (self.significant is False and not self.best_config):
            return 0.0  # nothing was applied; `delta` describes the discarded candidate
        if self.significance_basis.startswith("held_out") and self.delta is not None:
            return self.delta
        return self.improvement

    @property
    def train_baseline_score(self) -> float:
        """Alias of :attr:`baseline_score`, named for what it is measured on."""
        return self.baseline_score

    @property
    def train_best_score(self) -> float:
        """Alias of :attr:`best_score`: the winner's score on the rows that chose it."""
        return self.best_score

    @property
    def train_improvement(self) -> float:
        """Alias of :attr:`improvement` (training rows; selection-biased)."""
        return self.improvement

    @property
    def improved(self) -> bool:
        """``True`` only for a significant gain over the untuned agent.

        With ``objective="cost"``, only for a configuration shown to be cheaper
        and to score within the margin. A hand-built result with no
        significance evidence (``significant is None``) falls back to
        comparing the two scores.
        """
        if self.objective == "cost":
            return bool(self.significant) and self._cheaper
        if self.significant is None:
            return self.best_score > self.baseline_score
        return self.significant and self.best_score > self.baseline_score

    @property
    def _cheaper(self) -> bool:
        known = self.best_cost is not None and self.baseline_cost is not None
        return known and self.best_cost < self.baseline_cost  # type: ignore[operator]

    @property
    def improvement(self) -> float:
        """``best_score - baseline_score``, on the **training** rows.

        These are the rows the search selected the winner on, so this figure
        flatters it. Quote :attr:`headline_improvement` instead.
        """
        return self.best_score - self.baseline_score

    @property
    def n_evals(self) -> int:
        return len(self.history)

    def to_config(
        self,
        path: str | Path | None = None,
        *,
        header: bool = True,
    ) -> dict[str, Any]:
        """Export the winning configuration as a reviewable, nested mapping.

        :attr:`best_config` is applied *in place*, to live objects, and dies with
        the process. For any project whose prompts are version-controlled that is
        the wrong end state -- and an LLM-rewritten prompt reaching production
        without a human reading the diff is worse than a lost tuning run.

        This turns the result into an artifact, so the loop becomes
        **optimize -> diff -> review -> commit** and the application keeps
        loading its prompts from the YAML it always did::

            result.to_config("specialists/.config/tuned.yaml")

        Parameter names follow the ``"<component>.<knob>"`` convention, so the
        flat config nests by component. A name with no prefix stays at the top
        level as a scalar, so it round-trips back under its own name::

            researcher:
              system_prompt: |
                You are a careful researcher...
              temperature: 0.2
            writer:
              model: gpt-5.6-luna
            temperature: 0.2        # a bare name, unchanged

        Round-trips through :func:`load_tuned_config`, which flattens it back
        for :meth:`OptimizableAgent.apply`.

        The format follows the extension: ``.json`` writes JSON, anything else
        writes YAML. Provenance -- baseline, best and validation scores, and the
        number of evaluations -- travels with the config, so a diff shows *what
        it bought* rather than only what changed. In YAML that is a comment
        header; JSON has no comments, so it goes in a ``"_provenance"`` key
        which :func:`load_tuned_config` ignores.

        **Live objects are described, not exported.** A ``TOOL``/``SKILL``
        parameter holds callables or SDK objects, which no YAML or JSON encoder
        can represent. Writing a stand-in string would be worse than useless:
        :meth:`OptimizableAgent.apply` would later set that string over the real
        tool list and break the agent. So such parameters are listed -- by
        ``module:qualname``, which is what a reviewer wants to see anyway -- in a
        comment header (YAML) or under ``_provenance.unexportable`` (JSON), and
        left out of the config body, which therefore stays safely reloadable.
        That listing appears even when ``header=False``: silently dropping a
        tuned parameter is worse than two lines of comment.

        Args:
            path: Where to write. ``None`` returns the mapping without writing.
                The parent directory is created if needed.
            header: Record provenance in the file. Comments do not affect
                parsing or the round-trip.

        Returns:
            The nested ``{component: {knob: value}}`` mapping (never including
            the provenance block or unexportable parameters, so the return value
            is exactly the config that will apply cleanly).
        """
        nested, unexportable = self._export_body()
        if path is not None:
            destination = Path(path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.suffix.lower() == ".json":
                text, reloaded = self._json_export(nested, unexportable, header)
            else:
                text, reloaded = self._yaml_export(nested, unexportable, header)
            refuse_lossy_export(destination, nested, reloaded)
            destination.write_text(text, encoding="utf-8")
        return nested

    def _export_body(self) -> tuple[dict[str, Any], dict[str, str]]:
        """``(nested config, a description of each value left out of it)``."""
        nested: dict[str, Any] = {}
        unexportable: dict[str, str] = {}
        namespaces = {name.partition(".")[0] for name in self.best_config if "." in name}
        for name, value in self.best_config.items():
            component, _, knob = name.partition(".")
            if not exports_as_itself(name, value, namespaces):
                unexportable[name] = describe(value)
            elif knob:
                nested.setdefault(component, {})[knob] = value
            else:
                nested[name] = (
                    value  # a bare name stays a top-level scalar, so it reloads as itself
                )
        return nested, unexportable

    def _json_export(
        self, nested: dict[str, Any], unexportable: dict[str, str], header: bool
    ) -> tuple[str, Any]:
        """``(file text, what it parses back as)``; provenance goes in ``"_provenance"``."""
        payload = dict(nested)
        provenance = self._provenance() if header else {}
        if unexportable:
            provenance["unexportable"] = unexportable
        if provenance:
            payload[_PROVENANCE_KEY] = provenance
        text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        return text, json.loads(text)

    def _yaml_export(
        self, nested: dict[str, Any], unexportable: dict[str, str], header: bool
    ) -> tuple[str, Any]:
        """``(file text, what it parses back as)``; provenance goes in comments and a stamp."""
        import yaml

        body = dict(nested)
        if header:
            # The machine-readable half: what tells a stale file from a current one.
            body[_PROVENANCE_KEY] = self._provenance_stamp()
        text = yaml.safe_dump(body, sort_keys=True, allow_unicode=True, width=100)
        reloaded = yaml.safe_load(text)
        if unexportable:
            # Even with header=False: silently dropping a tuned parameter is worse.
            text = (
                "# Not exported (live objects, descriptive only):\n"
                + "".join(f"#   {k}: {v}\n" for k, v in sorted(unexportable.items()))
            ) + text
        if header:
            text = self._yaml_header() + text
        return text, reloaded

    def _yaml_header(self) -> str:
        """The comment block that records what the tuning run bought."""
        provenance = self._provenance()
        return (
            "# Tuned by adapt-agent.\n"
            f"{self._headline_comment()}"
            f"{self._cost_comment()}"
            f"# training rows (selection-biased): "
            f"baseline={provenance['baseline_score']:.4f} "
            f"best={provenance['best_score']:.4f} "
            f"improvement={provenance['improvement']:+.4f} "
            f"validation={provenance['validation_score']}"
            f"{'' if provenance['validation_complete'] else ' (PARTIAL)'} "
            f"over {provenance['n_evals']} evals in "
            f"{provenance['duration_seconds']:.1f}s.\n"
            f"# significant={provenance['significant']} "
            f"verified={provenance['verified']} "
            f"p={fmt_p(provenance['p_value'])} n_rows={provenance['n_rows']} "
            f"repeats={provenance['repeats']} "
            f"basis={provenance['significance_basis'] or 'none'} "
            f"comparisons={provenance['n_comparisons']}.\n"
            "# Review this diff before committing: prompts here were "
            "machine-written.\n"
        )

    def _headline_comment(self) -> str:
        """The unbiased figure, first, when there is one."""
        if not self.significance_basis.startswith("held_out") or self.delta is None:
            return ""
        interval = ""
        if self.ci_low is not None and self.ci_high is not None:
            level = 1.0 - 2.0 * (self.alpha if self.alpha is not None else 0.05)
            interval = f" ({level:.0%} CI [{self.ci_low:+.4f}, {self.ci_high:+.4f}])"
        base = self.validation_baseline_score
        return (
            f"# held-out rows: untuned={'n/a' if base is None else format(base, '.4f')} "
            f"tuned={'n/a' if self.validation_score is None else format(self.validation_score, '.4f')} "
            f"delta={self.delta:+.4f}{interval} over {self.n_rows} rows.\n"
        )

    def _cost_comment(self) -> str:
        if self.objective != "cost":
            return ""
        pairs = [("training", self.baseline_cost, self.best_cost)]
        if self.validation_cost is not None:
            pairs.append(("held-out", self.validation_baseline_cost, self.validation_cost))
        costs = "; ".join(f"{rows} rows {fmt_change(a, b)}" for rows, a, b in pairs)
        return f"# cost per run, for a score within {self.margin:g}: {costs}.\n"

    def _cost_fields(self) -> dict[str, Any]:
        """What only a run for cost has to say."""
        if self.objective != "cost":
            return {}
        return {
            "objective": self.objective,
            "margin": self.margin,
            "baseline_cost": self.baseline_cost,
            "best_cost": self.best_cost,
            "validation_baseline_cost": self.validation_baseline_cost,
            "validation_cost": self.validation_cost,
            "cost_p_value": self.cost_p_value,
        }

    def _provenance_stamp(self) -> dict[str, Any]:
        """Identity of the export: layout version, library version, baseline hash."""
        from adapt_agent import __version__

        return {
            "schema_version": CONFIG_SCHEMA_VERSION,
            "adapt_agent_version": __version__,
            "baseline_fingerprint": dict(self.baseline_fingerprint),
        }

    def _provenance(self) -> dict[str, Any]:
        """What the tuning run bought, recorded alongside the config."""
        return {
            **self._provenance_stamp(),
            "headline_improvement": self.headline_improvement,
            "verified": self.verified,
            "baseline_score": self.baseline_score,
            "best_score": self.best_score,
            "improvement": self.improvement,
            "validation_score": self.validation_score,
            # Travels with the score it qualifies: the file outlives the run's logs.
            "validation_complete": self.validation_complete,
            "validation_baseline_score": self.validation_baseline_score,
            "validation_rejected": self.validation_rejected,
            "n_evals": self.n_evals,
            "duration_seconds": self.duration_seconds,
            **self._significance_fields(),
        }

    def _significance_fields(self) -> dict[str, Any]:
        return {
            "significant": self.significant,
            "delta": self.delta,
            "p_value": self.p_value,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_rows": self.n_rows,
            "repeats": self.repeats,
            "alpha": self.alpha,
            "significance_basis": self.significance_basis,
            "nondeterministic": self.nondeterministic,
            "untuned_parameters": list(self.untuned_parameters),
            "rejected_reason": self.rejected_reason,
            "min_detectable_effect": self.min_detectable_effect,
            "min_detectable_effect_adjusted": self.min_detectable_effect_adjusted,
            "inconclusive": self.inconclusive,
            "n_comparisons": self.n_comparisons,
            "alpha_corrected": self.alpha_corrected,
            "agent_calls": self.agent_calls,
            "restore_failed": self.restore_failed,
            "baseline_rows": self.baseline_rows,
            "baseline_errors": self.baseline_errors,
            "baseline_transient_errors": self.baseline_transient_errors,
            "baseline_first_error": self.baseline_first_error,
            "baseline_failed": self.baseline_failed,
            "cv_folds": self.cv_folds,
            "cv_agreement": self.cv_agreement,
            "usage": dict(self.usage),
            "budget_exhausted": self.budget_exhausted,
            "interrupted": self.interrupted,
            **self._cost_fields(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "improved": self.improved,
            "verified": self.verified,
            "headline_improvement": self.headline_improvement,
            "baseline_score": self.baseline_score,
            "best_score": self.best_score,
            "improvement": self.improvement,
            "validation_score": self.validation_score,
            "validation_complete": self.validation_complete,
            "validation_baseline_score": self.validation_baseline_score,
            "validation_rejected": self.validation_rejected,
            "n_evals": self.n_evals,
            "duration_seconds": self.duration_seconds,
            "best_config": self.best_config,
            "recommendations": list(self.recommendations),
            **self._significance_fields(),
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        verdict = ""
        if self.significant is not None:
            verdict = f", significant={self.significant} (p={fmt_p(self.p_value)}, n={self.n_rows})"
            verdict += f", basis={self.significance_basis or 'none'}"
        headline = ""
        if self.significance_basis.startswith("held_out") and self.delta is not None:
            headline = f"held_out_delta={self.delta:+.3f}, "
        if self.objective == "cost":
            headline += f"cost={fmt_change(self.baseline_cost, self.best_cost)}, "
        return (
            f"OptimizationResult({headline}train_baseline={self.baseline_score:.3f}, "
            f"train_best={self.best_score:.3f}, train_improvement={self.improvement:+.3f}, "
            f"evals={self.n_evals}, duration={self.duration_seconds:.1f}s{verdict})"
        )


@dataclass(frozen=True)
class _CostChange:
    """The mean cost of a run, untuned and tuned, over the rows that ran on both sides."""

    before: float
    after: float
    #: One-sided p-value of the paired test that a run costs less than it did.
    p_value: float


@dataclass
class _ValidationGate:
    """The final verdict on the search's winner, and what was done about it."""

    score: float | None = None
    complete: bool = True
    baseline_score: float | None = None
    #: The *held-out* check discarded the winner (``validation_rejected``).
    rejected: bool = False
    rejected_config: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    #: The paired comparison the verdict rests on, when one could be made.
    comparison: PairedComparison | None = None
    #: ``"held_out"``, ``"held_out_auto"``, ``"training"`` or ``""``.
    basis: str = ""
    #: The winner was discarded, by the held-out check *or* the training one.
    discarded: bool = False
    reason: str = ""
    #: A verdict was reached (``False`` for a nested stage, whose pipeline decides for it).
    assessed: bool = True
    #: A positive gain that could not be confirmed (see ``OptimizationResult``).
    inconclusive: bool = False
    #: Candidates the verdict's significance level was corrected for.
    n_comparisons: int = 1
    #: The level the verdict used after that correction.
    alpha_used: float | None = None
    #: Smallest gain the check could have confirmed on its rows.
    mde: float | None = None
    #: The same for a winner picked among ``n_comparisons`` (reported when ``mde_is_adjusted``).
    mde_adjusted: float | None = None
    mde_is_adjusted: bool = False
    #: With ``objective="cost"``: what a run costs on the rows the verdict was reached on.
    costs: _CostChange | None = None


@dataclass
class _Budget:
    """Run-level spend, shared by every stage of a pipeline.

    ``max_evals`` counts trials; a trial on a non-deterministic target costs
    ``2 * repeats`` passes over the dataset, and the baseline, the
    non-determinism probe and the final check add more. These count what is
    actually spent.
    """

    max_agent_calls: int | None = None
    max_seconds: float | None = None
    max_tokens: int | None = None
    max_cost: float | None = None
    started_at: float = 0.0
    agent_calls: int = 0
    #: Rows started but not yet finished (each has made at least one call).
    in_flight: int = 0
    usage: dict[str, float] = field(default_factory=dict)
    reason: str = ""
    #: Candidates measured in parallel account from several threads.
    lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)
    #: Calls the final check will still need, so the search stops early enough to leave them.
    reserve: Callable[[], int] | None = None
    #: False once the search is over: the final check is always allowed to run.
    armed: bool = True
    #: Set when an ``aoptimize()`` task is cancelled (see :meth:`check_cancelled`).
    cancel: threading.Event | None = None

    def check_cancelled(self) -> None:
        """Stop a run whose ``aoptimize()`` task was cancelled.

        Raises ``asyncio.CancelledError`` on the thread running the search. It
        is a ``BaseException``, so nothing that tolerates a flaky proposer or
        a failed pipeline stage swallows it: the run unwinds, the agent is
        restored and the exception carries ``partial_result``.
        """
        if self.cancel is not None and self.cancel.is_set():
            raise asyncio.CancelledError("aoptimize() was cancelled")

    def stop_if_spent(self, where: str, outcome: str) -> None:
        """Raise :class:`_BudgetStop` once a limit is reached, while the search is on."""
        if not self.armed:
            return
        reason = self.exhausted()
        if reason:
            raise _BudgetStop(f"Run budget reached {where}: {reason}. {outcome}")

    def add_usage(self, prefix: str, numbers: dict[str, float]) -> None:
        """Add ``numbers`` to the run's usage under ``prefix`` (thread-safe)."""
        with self.lock:
            for key, value in numbers.items():
                name = f"{prefix}{key}"
                self.usage[name] = self.usage.get(name, 0.0) + float(value)

    def account_row(self, result: ExampleResult) -> None:
        """Count one finished row (called between rows, by the row guard)."""
        self.agent_calls += max(1, int(getattr(result, "attempts", 1) or 1))
        for key, value in (getattr(result, "usage", None) or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.usage[key] = self.usage.get(key, 0.0) + float(value)

    def account(self, report: EvaluationReport) -> None:
        calls = getattr(report, "n_agent_calls", 0) or getattr(report, "n_evaluated", 0) or 0
        self.agent_calls += int(calls)
        for key, value in (getattr(report, "usage", None) or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.usage[key] = self.usage.get(key, 0.0) + float(value)

    def tokens(self, *, evaluation_only: bool = False) -> float:
        """Tokens reported so far: the agent's, the scoring judge's, the proposer's.

        Each source (the key's prefix: none, ``judge_``, ``proposer_``) is
        counted by its input + output tokens when it reports them and by its
        ``total_tokens`` otherwise -- separately, so an agent that reports only
        a total is still counted beside a judge that reports the split.
        ``evaluation_only`` leaves the proposer's out (see :meth:`exhausted`).
        """
        split: dict[str, float] = {}
        whole: dict[str, float] = {}
        for key, value in self.usage.items():
            for suffix, into in (
                ("input_tokens", split),
                ("output_tokens", split),
                ("total_tokens", whole),
            ):
                if key.endswith(suffix):
                    prefix = key[: -len(suffix)]
                    into[prefix] = into.get(prefix, 0.0) + value
        total = 0.0
        for prefix in {*split, *whole}:
            if evaluation_only and prefix == _PROPOSER_PREFIX:
                continue
            total += split[prefix] if split.get(prefix) else whole.get(prefix, 0.0)
        return total

    def cost(self, *, evaluation_only: bool = False) -> float:
        """What is known to have been spent, ``partial_cost_usd`` included (see :meth:`tokens`)."""
        return sum(
            v
            for k, v in self.usage.items()
            if k.endswith("cost_usd") and not (evaluation_only and k.startswith(_PROPOSER_PREFIX))
        )

    def exhausted(self) -> str:
        """Which limit has been reached ("" while within all of them). Sticky.

        "Reached" includes what the final check is still going to need: its
        calls are known (:attr:`reserve`), and its time, tokens and cost are
        projected from the run's own averages per call so far. The proposer's
        spend counts towards the limits but not towards that average: the
        final check evaluates, it does not propose.
        """
        if self.reason:
            return self.reason
        elapsed = time.perf_counter() - self.started_at
        self.reason = self._limit_reached(elapsed, self._held_back())
        return self.reason

    def _held_back(self) -> int:
        """Calls kept for the final check: an estimate, never the reason a run fails."""
        if self.reserve is None:
            return 0
        try:
            return max(0, int(self.reserve()))
        except Exception:
            return 0

    def _with_final_check(self, spent: float, evaluated: float, held: int) -> float:
        """``spent`` plus ``held`` more calls at the rate ``evaluated`` was spent per call."""
        if not self.agent_calls:
            return spent
        return spent + held * evaluated / self.agent_calls

    def _limit_reached(self, elapsed: float, held: int) -> str:
        kept = f", {held} call(s) kept for the final check" if held else ""
        if self.max_agent_calls is not None and self.agent_calls + held >= self.max_agent_calls:
            return self._calls_reason(self.max_agent_calls, held, kept)
        if (
            self.max_seconds is not None
            and self._with_final_check(elapsed, elapsed, held) >= self.max_seconds
        ):
            return f"max_seconds={self.max_seconds:g} ({elapsed:.1f}s elapsed{kept})"
        if (
            self.max_tokens is not None
            and self._with_final_check(self.tokens(), self.tokens(evaluation_only=True), held)
            >= self.max_tokens
        ):
            return f"max_tokens={self.max_tokens} ({self.tokens():.0f} used{kept})"
        if (
            self.max_cost is not None
            and self._with_final_check(self.cost(), self.cost(evaluation_only=True), held)
            >= self.max_cost
        ):
            return f"max_cost={self.max_cost:g} ({self.cost():.4f} spent{kept})"
        return ""

    def _calls_reason(self, limit: int, held: int, kept: str) -> str:
        if held >= limit:
            return (
                f"max_agent_calls={limit} is smaller than the {held} "
                f"call(s) the final check alone needs ({self.agent_calls} made)"
            )
        return f"max_agent_calls={limit} ({self.agent_calls} made{kept})"


class _BudgetStop(BudgetExhaustedError):
    """A run budget ran out part-way through a dataset pass.

    The pass is abandoned and nothing from it is scored. Raised by the row
    guard; the search loop catches it and goes on to the final check.
    """


class _PassGuard:
    """Row-level budget enforcement for one dataset pass (see ``row_guard``)."""

    def __init__(self, budget: _Budget):
        self.budget = budget
        self.rows = 0
        self._lock = threading.Lock()

    def before_row(self) -> None:
        self.budget.check_cancelled()
        self.budget.stop_if_spent(
            "part-way through a dataset pass", "The partial pass was discarded."
        )
        with self.budget.lock:
            self.budget.in_flight += 1

    def after_row(self, result: ExampleResult) -> None:
        with self._lock:
            self.rows += 1
        with self.budget.lock:
            self.budget.in_flight = max(0, self.budget.in_flight - 1)
            self.budget.account_row(result)


#: Prefix of the ``usage`` keys that hold what proposers spent on their judge.
_PROPOSER_PREFIX = "proposer_"

#: Judge methods that reach the model: through a :class:`_MeteredJudge` each is budgeted.
_METERED_CALLS = frozenset(
    {"improve_prompt", "critique", "suggest_tools", "compare", "score", "red_team"}
)

#: The cancellation flag of the ``aoptimize()`` call running on this thread.
_CANCEL: contextvars.ContextVar[threading.Event | None] = contextvars.ContextVar(
    "adapt_optimize_cancel", default=None
)


class _MeteredJudge:
    """A judge whose model calls are charged to a run budget.

    Proposers reach their judge through this wrapper (see
    ``ProposalContext.metered``). Everything is forwarded to the judge. Before
    each call that reaches the model the run budgets are checked -- a spent
    budget raises :class:`_BudgetStop` instead of making the call -- and after
    it the tokens and cost the judge's provider reported are added to the
    run's usage under ``proposer_*``, where ``max_tokens`` and ``max_cost``
    count them. A provider that reports nothing is counted as calls only
    (``proposer_calls``): like an agent that reports no usage, it cannot be
    limited by tokens or cost.
    """

    def __init__(self, judge: Any, budget: _Budget, *, enforce: bool = True):
        self._judge = judge
        self._budget = budget
        self._enforce = enforce

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._judge, name)
        if name not in _METERED_CALLS or not callable(attr):
            return attr

        def call(*args: Any, **kwargs: Any) -> Any:
            return self._charge(attr, args, kwargs)

        return call

    def _charge(self, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        budget = self._budget
        budget.check_cancelled()
        if self._enforce:
            budget.stop_if_spent("before a proposer's judge call", "The call was not made.")
        provider = getattr(self._judge, "complete", None)
        reset = getattr(provider, "_reset_thread_usage", None)
        read = getattr(provider, "_thread_usage", None)
        before = getattr(provider, "last_usage", None)
        if callable(reset):
            try:
                reset()
            except Exception:  # usage is telemetry, never fatal
                pass
        try:
            return fn(*args, **kwargs)
        finally:
            spent = reported_usage(provider, read, before)
            spent["calls"] = 1.0
            budget.add_usage(_PROPOSER_PREFIX, spent)


def reported_usage(provider: Any, read: Any, before: Any) -> dict[str, float]:
    """What a judge's provider says its last call spent (empty when it says nothing)."""
    from adapt_agent.optimization.extractors import usage_numbers

    try:
        if callable(read):
            return dict(usage_numbers(read()) or {})
        last = getattr(provider, "last_usage", None)
        if last is not None and last is not before:
            return dict(usage_numbers(last) or {})
    except Exception:
        pass
    return {}


#: Default ``repeats`` for a non-deterministic target; each is a dataset pass for both sides.
DEFAULT_NONDETERMINISTIC_REPEATS = 3

#: Sentinel for "attribute was absent" when a pipeline borrows a stage.
_MISSING = object()


class Optimizer:
    """Base class with the shared optimize loop and evaluation plumbing.

    Args:
        harness: The :class:`EvaluationHarness` used to score configurations.
        max_evals: Hard cap on candidate evaluations (budget guard): the number
            of trials, each a comparison of one candidate with the incumbent.
            Must be at least 1. With ``repeats > 1`` a trial costs
            ``2 * repeats`` passes over the dataset.
        seed: RNG seed for reproducible search. The RNG is re-seeded at the
            start of every ``optimize`` call, so one instance reused for
            several runs proposes the same trials each time.
        min_improvement: Minimum mean per-row gain (the *effect size*) a
            candidate must show over the current best, on top of passing the
            significance test. Defaults to ``1e-3``: small enough to keep real
            gains, but large enough to avoid *chasing judge noise*.
        objective: ``"score"`` (default) keeps a candidate that scores
            significantly better. ``"cost"`` keeps one that is **cheaper and as
            good**: its runs cost less than the best so far's on the same rows
            (the agent's own ``cost_usd``, no judge's), and the paired test
            shows its score is not worse than the *untuned* agent's by more
            than ``margin``, at ``alpha``. The final check asks the same of the
            held-out rows, and that the saving is more than chance would give.
            Every run must report a cost
            (:func:`~adapt_agent.optimization.pricing.set_model_prices`):
            otherwise ``ValueError``, once the baseline has run.
        margin: With ``objective="cost"``, the most the mean score may lose
            (default ``0.02``). ``min_improvement`` is not used then. The test
            is against the untuned agent throughout, so small losses cannot add
            up from one accepted candidate to the next in a run; they can from
            one run to the next. A tight margin takes many rows: with no loss on
            any, 149 to show 0.02, 59 for 0.05 and 29 for 0.1
            (:func:`~adapt_agent.optimization.significance.min_rows_for_margin`),
            and more when they also picked the winner. On fewer only a score
            that is significantly better will do; see ``allow_small_sample``.
        alpha: Significance level of the paired test every acceptance rests on
            (default ``0.05``). A candidate replaces the incumbent only if its
            per-row deltas are unlikely under "the change does nothing"; see
            :mod:`adapt_agent.optimization.significance`.
        repeats: Measurements of each configuration per comparison, with the
            incumbent and the challenger re-measured alternately on the same
            rows. ``None`` (default) means 1 for a deterministic target and
            :data:`DEFAULT_NONDETERMINISTIC_REPEATS` once the baseline is found
            to be non-deterministic. Any value above 1 makes every measurement
            a real re-run (the evaluation cache is bypassed).
        detect_nondeterminism: Re-run the baseline once and compare per-row
            results (default ``True``; one extra pass). A target whose rows
            change between identical runs is measured with ``repeats`` and a
            warning, rather than having its noise read as signal. Skipped when
            ``repeats`` is given explicitly.
        holdout_fraction: When no ``val_dataset`` is given, hold out this
            fraction of the golden set for the final check (default ``0.25``)
            -- but only when the hold-out would be able to confirm a gain of
            ``holdout_mde`` and both parts keep at least ``min_holdout_rows``
            rows; a smaller set is searched whole and the result says so. ``0``
            disables the automatic split.
        min_holdout_rows: Rows each side of an automatic split must keep
            (default 10).
        holdout_mde: The gain an automatic hold-out must be able to confirm
            before one is taken (default ``0.1``, i.e. ten points on a
            pass/fail metric -- a hold-out of at least 50 rows at
            ``alpha=0.05``, so a golden set of 200 at the default fraction).
            A smaller hold-out rejects most real gains: ten held-out rows can
            only confirm a 50-point one. Below the threshold the whole set is
            searched and the winner is judged on the training rows with a
            multiple-comparison correction instead. ``None`` drops the rule
            (only ``min_holdout_rows`` applies). With ``objective="cost"`` the
            hold-out must instead be large enough to show ``margin``. An
            explicit ``val_dataset``
            is always used, whatever its size; the result reports what it
            could have confirmed (``min_detectable_effect``).
        correct_multiple_comparisons: On the training basis, adjust the
            winner's p-value for having been picked as the best of every
            candidate the search compared on those rows (a max-statistic
            sign-flip test; default ``True``). ``False`` tests the winner as if
            it had been the only candidate, as earlier releases did, which
            with fifty candidates of no real effect reports an improvement
            about a third of the time. A noisy target is corrected too, though
            its final comparison is measured afresh: that takes away the luck
            of the draw, not that of the rows. With ``objective="cost"`` the
            level is divided by the number of candidates.
        allow_empty_search: Return the untuned baseline, as earlier releases
            did, when the strategy finds no parameter it can vary. The default
            (``False``) raises :class:`~adapt_agent.exceptions.NoTunableParametersError`
            before anything is evaluated: a run that cannot change anything
            is nearly always a wiring mistake, and reporting it as
            "no improvement found" hides that.
        max_agent_calls: Stop the search once the run has made this many calls
            to the agent, retries included (default ``None``: no limit). See
            *Budgets* below.
        max_seconds: Stop the search once this many wall-clock seconds have
            passed.
        max_tokens: Stop the search once the run has reported this many
            tokens: the agent's input + output, a provider-backed scoring
            judge's, and what proposers spend on their judge (critiques and
            prompt rewrites). Counts only what the agent's results and the
            judges' providers report.
        max_cost: Stop the search once the run has reported this much cost
            (the ``cost_usd`` some frameworks' results carry, the scoring
            judge's and the proposers'). An agent whose results
            carry no cost counts towards it only when its model has a price
            (:func:`~adapt_agent.optimization.pricing.set_model_prices`).
        on_trial: ``callable(trial)`` invoked after every recorded
            :class:`Trial` (errored ones included). For progress bars and
            external logging. An ``Exception`` raised here is logged and the
            run carries on -- a progress display must not cost an hour of
            evaluation. A ``BaseException`` (``KeyboardInterrupt``,
            ``SystemExit``) stops the run the way ``Ctrl-C`` does: the agent
            is restored and the exception carries ``partial_result``.
        checkpoint_path: A JSON Lines file. Every completed evaluation and
            every trial is appended to it as it happens, so an interrupted run
            leaves a record. Re-running the same optimisation with the same
            path **resumes**: an evaluation already in the file (same metrics,
            same dataset rows, same live parameter values) is read back
            instead of re-run. Only a deterministic target resumes this way --
            a repeated measurement must be a fresh draw -- and a configuration
            holding live objects (tools) is always re-measured, and so is one
            that would win a search for ``"cost"``, as prices may have changed
            since. A file written
            for different metrics, a different dataset or a different search
            space raises :class:`~adapt_agent.exceptions.CheckpointMismatchError`
            rather than being appended to.
        verify: How the final verdict is reached. ``"holdout"`` (default): on
            held-out rows when there are any (``val_dataset`` or the automatic
            split), otherwise on the training rows with the selection
            adjustment. The automatic split keeps rows with the same input on
            one side; a ``val_dataset`` sharing an input with the training rows
            raises ``ValueError`` before any agent call (unless
            ``validation_gate=False``). ``"cv"``: by cross-fitting -- the whole search is run
            on ``cv_folds - 1`` parts of the dataset and its winner scored on
            the part it never saw, for every part; the pooled held-out deltas
            are the verdict (``significance_basis="held_out_cv"``). For a set
            too small to give up a hold-out. Costs ``cv_folds + 1`` searches.
            An explicit ``val_dataset`` takes precedence and is used instead.
        cv_folds: Folds for ``verify="cv"`` (default 5; the dataset needs at
            least two rows per fold). Rows with the same input share a fold;
            fewer distinct inputs than folds raises ``ValueError``.
        constraints: Guardrails a candidate must respect to be accepted,
            ``{measure: (op, limit)}`` with ``op`` ``"<="`` or ``">="``.
            ``measure`` is ``"latency"`` (mean seconds per row),
            ``"latency_p95"``, ``"cost"``, ``"tokens"``, a metric's name, or a
            key of the report's ``usage``. ``"cost"`` and ``"tokens"`` are the
            **agent's own** spend -- what the configuration costs where it is
            deployed, with no judge beside it. ``"total_cost"`` and
            ``"total_tokens"`` add what the scoring judge spent grading it
            (``"judge_cost"`` / ``"judge_tokens"`` are that part alone), for
            bounding what a candidate costs to *evaluate*. ``limit`` is **relative to the
            baseline**: ``{"latency_p95": ("<=", 1.2)}`` allows at most 20%
            slower than the untuned agent. A third element ``"absolute"``
            makes it a plain bound: ``{"safety": (">=", 0.95, "absolute")}``.
            A trial that breaks one is recorded with
            :attr:`Trial.constraint_violations` and never accepted.
        agent_factory: ``callable()`` returning a **fresh, independent** copy
            of the agent being optimized. With it, the candidates of a sweep
            are measured ``candidate_workers`` at a time, each on its own
            copy; without it they are measured one after another on the live
            agent. Used by grid search, random search, coordinate ascent and
            the evolutionary strategy (one generation at a time), on a
            deterministic target with evaluation caching on. Results are
            identical to a serial run.
        candidate_workers: How many copies ``agent_factory`` is asked for
            (default 4).
        allow_small_sample: A comparison over fewer rows than any outcome
            could make significant (five at ``alpha=0.05``) cannot reach a
            verdict. ``True`` (default) decides such comparisons on the point
            estimate -- the agent can still be tuned on a toy set -- but the
            result reports ``significant=False`` and ``improved=False`` and says
            why. With ``objective="cost"`` that is any number of rows too small
            to show ``margin``, and a cheaper candidate must have scored no
            worse on them. ``False`` accepts nothing that has not been shown
            significant.
        judge: Optional LLM judge made available to proposers.
        proposer_judge: A *separate* judge for the proposing side -- critiquing
            failures and rewriting prompts -- leaving ``judge`` (or whatever
            judge backs the harness's metric) to do the scoring. When one model
            both writes a candidate and marks it, the mark is not independent:
            a model tends to prefer text in its own style, and a rewrite can
            learn what the marker rewards rather than what the task needs.
            Pass a judge built on a different model family here to break that
            loop. Defaults to ``judge``. When the proposing judge turns out to
            be the scoring judge, the run says so in
            ``OptimizationResult.recommendations`` -- and the validation gate
            cannot help, because the same judge scores the held-out set too.
        validation_gate: When ``True`` (default) and there is a held-out set
            (``val_dataset``, or the automatic split), the winning
            configuration is applied only if it shows a **gain** over the
            untuned agent on those rows: significant under the paired test, or
            -- on a held-out set too small for any outcome to be significant,
            with ``allow_small_sample`` -- a positive point estimate. Not
            scoring worse is not enough: a no-op that won the training search
            by luck does not regress either. The search only ever sees the
            training data, and is rewarded for whatever raises that one number
            -- including a prompt that has memorised the training rows. The
            held-out set is the one thing it cannot have fitted, so it gets the
            final say. A rejected run leaves the agent exactly as it was and
            reports ``validation_rejected=True``. Rows lost to throttling in
            either held-out pass drop out of *both* sides of the comparison.
            ``False`` reports the held-out score without acting on it; the
            training verdict then decides.
        validation_tolerance: No longer used, and refused loudly (a
            ``FutureWarning``) when given: the gate used to accept anything
            within this distance of the baseline, which let a no-op through.
            The held-out requirement is now a gain, sized by ``min_improvement``
            and ``alpha``.
        cache_evaluations: Reuse the report of an already-measured
            configuration instead of re-running the agent over the dataset
            (default ``True``). The cache is keyed on this optimizer's
            ``harness`` *and* the *live parameter state* at evaluation time --
            the harness because a report is only reusable by the evaluator
            that would have produced it, and the live state (rather than the
            candidate diff) because that is what lets a stage baseline hit a
            previous stage's winning trial reached through a different
            config. It lives for one ``optimize`` call -- or one pipeline
            run, where :class:`PipelineOptimizer` shares one cache across
            stages that carry the same harness, so each such stage's baseline
            stops costing a full-dataset pass. Only complete reports are
            reused, so the transient-failure machinery (baseline re-runs,
            incomplete-trial exclusion) is unaffected. Set ``False`` to
            re-measure every configuration. (A non-deterministic target does
            not need this: its repeated measurements always bypass the cache;
            see ``repeats``.) A pipeline's own ``False`` also
            suppresses caching in every stage for that run, even one left at
            its own default ``True``; a stage's own ``False`` inside a
            caching pipeline is still respected.
        suggest_tools: When True *and* a ``judge`` is set, after the search the
            optimizer asks the judge to propose NEW tools/skills for components
            that own a TOOL/SKILL parameter and records them as advisory
            ``recommendations`` (never applied automatically). Off by default;
            :func:`make_default_optimizer` turns it on when a judge is present.
        verbose: Emit per-trial logging at INFO level: each trial logs its
            position out of the run's evaluation budget (``max_evals``) and
            the wall-clock time elapsed since the run started (e.g.
            ``trial 5/60 score=0.7100 ACCEPT (142.3s elapsed)``), so a long
            run distinguishes "still working" from "hung" without needing an
            external progress indicator. The denominator is each optimizer's
            own budget: a :class:`PipelineOptimizer` stage logs against its
            *own* (budget-clamped) ``max_evals``, and the pipeline itself logs
            against the shared overall budget.

    **Budgets.** ``max_evals`` counts trials, not spend. The four run budgets
    (``max_agent_calls``, ``max_seconds``, ``max_tokens``, ``max_cost``) count
    what is actually spent and are checked **before every row**
    and before every call a proposer makes to its judge: a pass that would
    cross a limit is abandoned and discarded, never scored on the rows it
    happened to reach, and a rewrite that would is not requested. When one runs out the search stops, the
    final check still runs on the best configuration found (it is what makes
    the result trustworthy; enough calls for it are held back from the search,
    and it is the one thing allowed to finish past ``max_seconds``,
    ``max_tokens`` or ``max_cost``), and the result names the budget in
    ``budget_exhausted``. A budget too small to measure the baseline raises
    :class:`~adapt_agent.exceptions.BudgetExhaustedError`.

    **Interruption.** If the run is interrupted -- ``Ctrl-C``, a provider
    outage, an exception from ``on_trial`` -- the agent is restored to the
    configuration it arrived with and the exception is re-raised carrying
    ``partial_result``: an :class:`OptimizationResult` with the history so
    far and the best configuration found (unverified) in ``rejected_config``.
    The same object is left on :attr:`partial_result` (``None`` once a run
    finishes), the place to read it after a cancelled ``aoptimize()``: asyncio
    may hand the awaiter a different exception than the one that carries it
    (``asyncio.wait_for`` raises ``TimeoutError``).
    """

    strategy_name = "optimizer"

    def __init__(
        self,
        harness: EvaluationHarness,
        *,
        max_evals: int = 50,
        seed: int | None = 0,
        min_improvement: float = 1e-3,
        judge: Any = None,
        suggest_tools: bool = False,
        cache_evaluations: bool = True,
        verbose: bool = False,
        validation_gate: bool = True,
        validation_tolerance: float | None = None,
        proposer_judge: Any = None,
        alpha: float = 0.05,
        repeats: int | None = None,
        detect_nondeterminism: bool = True,
        holdout_fraction: float = 0.25,
        min_holdout_rows: int = 10,
        allow_small_sample: bool = True,
        holdout_mde: float | None = 0.1,
        verify: str = "holdout",
        cv_folds: int = 5,
        constraints: dict[str, Any] | None = None,
        agent_factory: Callable[[], Any] | None = None,
        candidate_workers: int = 4,
        correct_multiple_comparisons: bool = True,
        allow_empty_search: bool = False,
        max_agent_calls: int | None = None,
        max_seconds: float | None = None,
        max_tokens: int | None = None,
        max_cost: float | None = None,
        on_trial: Callable[[Trial], Any] | None = None,
        checkpoint_path: str | Path | None = None,
        checkpoint_tag: str | None = None,
        objective: str = "score",
        margin: float = 0.02,
    ):
        check_objective(objective, margin)
        check_scores_for(objective, harness)
        check_run_budgets(max_evals, max_agent_calls, max_tokens, max_seconds, max_cost)
        check_measurement_options(
            holdout_mde=holdout_mde,
            on_trial=on_trial,
            alpha=alpha,
            repeats=repeats,
            holdout_fraction=holdout_fraction,
            min_holdout_rows=min_holdout_rows,
            min_improvement=min_improvement,
        )
        if validation_tolerance is not None:
            # Accepting it silently would promise a gate that no longer exists.
            warnings.warn(
                "validation_tolerance is no longer used: the validation gate now requires a "
                "held-out gain (see min_improvement and alpha), not merely no regression.",
                FutureWarning,
                stacklevel=2,
            )
        check_verification(verify, cv_folds)
        parsed_constraints = parse_constraints(constraints)
        if agent_factory is not None and not callable(agent_factory):
            raise ValueError("agent_factory must be a callable returning a fresh agent")
        check_budget("candidate_workers", candidate_workers)
        self.harness = harness
        self.max_evals = max_evals
        self.seed = seed
        self.min_improvement = min_improvement
        self.objective = objective
        self.margin = margin
        # What a run for cost holds every score against: the untuned agent's rows.
        self._untuned_rows: list[float | None] | None = None
        # A cross-validated run for cost: every row's cost untuned, and at each fold's winner.
        self._cv_costs: tuple[list[float | None], list[float | None]] = ([], [])
        self.validation_gate = validation_gate
        self.validation_tolerance = validation_tolerance
        self.alpha = alpha
        self.repeats = repeats
        self.detect_nondeterminism = detect_nondeterminism
        self.holdout_fraction = holdout_fraction
        self.min_holdout_rows = min_holdout_rows
        self.allow_small_sample = allow_small_sample
        self.holdout_mde = holdout_mde
        self.verify = verify
        self.cv_folds = cv_folds
        self._cv_inner = False
        self.constraints = parsed_constraints
        self.agent_factory = agent_factory
        self.candidate_workers = candidate_workers
        self._workers: list[OptimizableAgent] | None = None
        self._constraint_base: dict[str, float] | None = None
        self.correct_multiple_comparisons = correct_multiple_comparisons
        self.allow_empty_search = allow_empty_search
        self.max_agent_calls = max_agent_calls
        self.max_seconds = max_seconds
        self.max_tokens = max_tokens
        self.max_cost = max_cost
        self.on_trial = on_trial
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.checkpoint_tag = checkpoint_tag
        #: The partial result of the last interrupted run (see *Interruption* above).
        self.partial_result: OptimizationResult | None = None
        # One optimisation at a time: the run's budget, cache and trial log live here.
        self._run_lock = threading.Lock()
        # (rows, agent errors, transient errors, first error) of this run's baseline pass.
        self._baseline_stats: tuple[int, int, int, str] | None = None
        # Run-level spend and trial log: owned per run, or injected by a pipeline.
        self._budget: _Budget | None = None
        self._checkpoint: _Checkpoint | None = None
        self._trial_rows: list[tuple[float | None, ...] | None] | None = None
        # Why an automatic hold-out was skipped as underpowered, for the recommendations.
        self._holdout_note = ""
        # What a run for cost cannot show on its rows, for the same place.
        self._margin_note = ""
        # This run's measurement mode: is the target non-deterministic, and how many repeats.
        self._nondeterministic = False
        self._repeats_eff = repeats if repeats is not None else 1
        # (parameter, repr(few-shot block)) -> the rows it was copied from, never scored on.
        self._demo_rows: dict[tuple[str, str], frozenset[int]] = {}
        # A pipeline stage: the pipeline owns the split, the non-determinism check and verdict.
        self._nested = False
        self.judge = judge
        self.proposer_judge = proposer_judge
        self.suggest_tools = suggest_tools
        self.cache_evaluations = cache_evaluations
        self.verbose = verbose
        self._rng = random.Random(seed)
        # The baseline every candidate is composed on, set by the strategy before its search.
        self._baseline_snapshot: dict[str, Any] = {}
        # Shared advisory-suggestion sink, replaced per ``optimize`` call.
        self._recommendations: list[str] = []
        # Log the shared-judge warning once per optimizer, not once per run.
        self._shared_judge_warned = False
        # Report cache: owned per run, or injected by a pipeline so stages share hits.
        self._eval_cache: dict[str, EvaluationReport] | None = None
        # Datasets the cache's keys refer to by id, kept alive with it.
        self._cache_pins: dict[int, Any] = {}
        # Wall-clock start of the current run (reset per call), for logs and duration_seconds.
        self._run_started_at: float = 0.0

    # -- public API ------------------------------------------------------------

    def optimize(
        self,
        agent: Any,
        dataset: GoldenDataset,
        *,
        val_dataset: GoldenDataset | None = None,
        runner: Any = None,
        components: dict[str, Any] | None = None,
        parameters: list[Parameter] | None = None,
    ) -> OptimizationResult:
        """Optimize ``agent`` against ``dataset`` and return the result.

        See :meth:`_run_optimize` for the behaviour. One optimisation runs on
        an optimizer instance at a time: the run's budget, cache and trial log
        live on the instance, so a second, concurrent call would read and
        write the first one's. It raises ``RuntimeError`` instead; build one
        optimizer per thread.
        """
        lock = getattr(self, "_run_lock", None)
        reentrant = getattr(self, "_nested", False) or getattr(self, "_cv_inner", False)
        if lock is None or reentrant:
            return self._run_optimize(
                agent,
                dataset,
                val_dataset=val_dataset,
                runner=runner,
                components=components,
                parameters=parameters,
            )
        if not lock.acquire(blocking=False):
            raise RuntimeError(
                f"{type(self).__name__}.optimize() is already running on this instance. An "
                "optimizer holds its run's budget, cache and trial log, so it cannot run two "
                "optimisations at once; create one optimizer per thread."
            )
        self._baseline_stats = None
        self.partial_result = None
        try:
            return self._stamp_baseline(
                self._run_optimize(
                    agent,
                    dataset,
                    val_dataset=val_dataset,
                    runner=runner,
                    components=components,
                    parameters=parameters,
                )
            )
        except BaseException as exc:
            partial = self._stamp_baseline(getattr(exc, "partial_result", None))
            if isinstance(partial, OptimizationResult):
                self.partial_result = partial
            raise
        finally:
            lock.release()

    async def aoptimize(
        self,
        agent: Any,
        dataset: GoldenDataset,
        *,
        val_dataset: GoldenDataset | None = None,
        runner: Any = None,
        components: dict[str, Any] | None = None,
        parameters: list[Parameter] | None = None,
    ) -> OptimizationResult:
        """:meth:`optimize`, awaitable: the same search, run in a worker thread.

        This is an entry point for code that lives in an event loop, not a
        faster search. The synchronous :meth:`optimize` runs unchanged on a
        thread (``asyncio.to_thread``) so the loop stays free while it works;
        the result, the trials and the verdict are those of :meth:`optimize`.
        Nothing about the search becomes concurrent: candidates are still
        measured one after another unless ``agent_factory`` /
        ``candidate_workers`` say otherwise, and rows one after another
        unless the harness has ``concurrency``.

        **Async agents** are driven the way :meth:`optimize` drives them: each
        call is run to completion on the worker thread's own event loop, not
        on the caller's. An agent whose client is bound to the caller's loop
        (a session opened there) must build its client inside the call, or be
        optimized with one made for the worker.

        **Cancellation.** Cancelling the awaiting task stops the run at the
        next row boundary -- a call already made to the agent cannot be
        interrupted, so the rows in flight finish first -- and the agent is
        put back to the configuration it arrived with before
        ``asyncio.CancelledError`` is raised here. The exception carries
        ``partial_result`` exactly as an interrupted :meth:`optimize` does,
        and the same object is left on :attr:`partial_result` of this
        optimizer -- read it there, because the exception that reaches *your*
        code is often not this one: ``asyncio.wait_for`` raises
        ``TimeoutError`` in its place. If the run happened to
        finish before it noticed, the configuration it applied is undone as
        well and its result is the partial result
        (``interrupted="CancelledError"``, the configuration in
        ``rejected_config``): a cancelled call never leaves the agent tuned.

        The one-run-per-instance rule holds here too: a second call on an
        optimizer that is already running raises ``RuntimeError``.
        """
        target = wrap(agent, runner=runner, components=components, parameters=parameters)
        cancel = threading.Event()

        def work() -> tuple[OptimizationResult | None, BaseException | None]:
            _CANCEL.set(cancel)  # ``to_thread`` copies the caller's context: only this run sees it
            try:
                return self.optimize(target, dataset, val_dataset=val_dataset), None
            except BaseException as exc:  # noqa: BLE001 -- re-raised on the caller's side
                return None, exc

        running = asyncio.ensure_future(on_worker_thread(work))
        cancelled: asyncio.CancelledError | None = None
        while True:
            try:
                result, failure = await asyncio.shield(running)
                break
            except asyncio.CancelledError as exc:
                cancel.set()
                if running.cancelled():
                    raise  # the loop is shutting down; the thread stops at its next row
                # The thread is still writing to the agent: wait until it is restored.
                cancelled = cancelled or exc
        if cancelled is None:
            if failure is not None:
                raise failure
            assert result is not None
            return result
        self._attach_partial(target, cancelled, result, failure)
        if failure is not None and not isinstance(failure, asyncio.CancelledError):
            raise cancelled from failure
        raise cancelled

    def _attach_partial(
        self,
        target: OptimizableAgent,
        cancelled: asyncio.CancelledError,
        result: OptimizationResult | None,
        failure: BaseException | None,
    ) -> None:
        """Leave a cancelled run's partial result on ``cancelled`` and on this optimizer."""
        partial = getattr(failure, "partial_result", None)
        if result is not None:  # the run finished before it reached a row boundary
            partial = self._undo_after_cancel(target, result)
        if isinstance(partial, OptimizationResult):
            self.partial_result = partial
        try:
            cancelled.partial_result = partial  # type: ignore[attr-defined]
        except Exception:
            pass

    def _undo_after_cancel(
        self, target: OptimizableAgent, result: OptimizationResult
    ) -> OptimizationResult:
        """Take back what a run applied when its ``aoptimize()`` was cancelled."""
        restore_failed = False
        try:
            target.restore(result.baseline_config)
        except Exception:
            restore_failed = True
            logger.error(
                "[%s] could not restore the agent after cancellation; it may hold the tuned "
                "configuration",
                self.strategy_name,
                exc_info=True,
            )
        note = (
            "Cancelled: the run had finished, but its aoptimize() call was cancelled, so the "
            "configuration it applied was taken back"
            + (" -- which FAILED (restore_failed=True)" if restore_failed else "")
            + ". It is in rejected_config."
        )
        return dataclasses.replace(
            result,
            best_config={},
            best_score=result.baseline_score,
            rejected_config=dict(result.best_config) or dict(result.rejected_config),
            rejected_reason=result.rejected_reason or "cancelled after the run finished",
            recommendations=[*result.recommendations, note],
            interrupted="CancelledError",
            restore_failed=restore_failed,
        )

    def _stamp_baseline(self, result: _ResultT) -> _ResultT:
        """Put what the baseline pass ran into on ``result`` (if it is one)."""
        stats = getattr(self, "_baseline_stats", None)
        if stats is not None and isinstance(result, OptimizationResult):
            (
                result.baseline_rows,
                result.baseline_errors,
                result.baseline_transient_errors,
                result.baseline_first_error,
            ) = stats
        return result

    def _note_baseline(self, report: EvaluationReport) -> None:
        cause = next((str(r.error) for r in report.results if r.error), "")
        self._baseline_stats = (
            report.n_evaluated,
            report.n_agent_errors,
            report.n_transient_errors,
            cause,
        )

    def _run_optimize(
        self,
        agent: Any,
        dataset: GoldenDataset,
        *,
        val_dataset: GoldenDataset | None = None,
        runner: Any = None,
        components: dict[str, Any] | None = None,
        parameters: list[Parameter] | None = None,
    ) -> OptimizationResult:
        """Optimize ``agent`` against ``dataset`` and return the result.

        The best configuration is applied to the live agent before returning --
        unless the final verdict discards it: no gain on the held-out set
        (``val_dataset``, or an automatic split of ``dataset``; see
        ``validation_gate``), or a gain that is not significant where enough
        rows exist to tell. A discarded run leaves the agent exactly as it was.
        Extra kwargs (``runner``/``components``/``parameters``) are forwarded to
        :func:`~adapt_agent.optimization.target.wrap` when ``agent`` is not
        already an :class:`OptimizableAgent`.

        Raises:
            ValueError: If ``dataset`` is empty, or ``val_dataset`` is given but
                empty (an empty held-out set would silently disable the gate).
        """
        target = wrap(agent, runner=runner, components=components, parameters=parameters)
        if not dataset:
            raise ValueError("Cannot optimize against an empty dataset")
        nested = getattr(self, "_nested", False)
        inner = getattr(self, "_cv_inner", False)  # one search of a cross-validated run
        if self._wants_cv(nested, val_dataset):
            return self._optimize_cv(target, dataset)
        owner = not nested and not inner
        if owner:
            self._require_tunable(target)
        # Re-seeded per call: a second run of one instance proposes the same trials as its first.
        self._rng = random.Random(self.seed)
        if inner or not nested:
            self._demo_rows = {}
        if owner:
            train, holdout, auto = self._divide(dataset, val_dataset)
        else:
            train, holdout, auto = dataset, val_dataset, False
        with self._owned_run(train, target, begin=not nested) as owns_run:
            return self._search_and_verify(
                target, train, holdout, auto, nested=nested, owner=owner, owns_run=owns_run
            )

    def _search_and_verify(
        self,
        target: OptimizableAgent,
        train: GoldenDataset,
        holdout: GoldenDataset | None,
        auto: bool,
        *,
        nested: bool,
        owner: bool,
        owns_run: bool,
    ) -> OptimizationResult:
        """Measure the baseline, search, and reach the verdict (an owner's, not a stage's)."""
        baseline_snapshot: dict[str, Any] | None = None
        state: _SearchState | None = None
        baseline_score = 0.0
        try:
            baseline_snapshot = target.snapshot()
            if owns_run and self._budget is not None:
                self._budget.reserve = lambda: self._verdict_reserve(train, holdout)
            baseline_report, baseline_rows = self._measure_baseline(
                target, train, constraints=not nested, probe=owner
            )
            baseline_score = baseline_report.score
            if self.verbose:
                logger.info(
                    "[%s] baseline score=%.4f (search budget: up to %d evals)",
                    self.strategy_name,
                    baseline_score,
                    self.max_evals,
                )
            # One sink for every ProposalContext, read back after the search.
            self._recommendations = []
            self._recommendations.extend(self._shared_judge_notes())
            state = _SearchState(
                best_config={},
                best_score=baseline_score,
                best_report=baseline_report,
                baseline_snapshot=baseline_snapshot,
                history=[],
                best_rows=baseline_rows,
                baseline_costs=self._costs([baseline_report]),
            )
            state.best_costs = state.baseline_costs
            self._search_within_budget(target, train, state)
            if owner:
                self._disarm_budget()
            apply_over(target, baseline_snapshot, state.best_config)
            gate = self._conclude(
                target, train, holdout, auto, baseline_report, baseline_rows, state, assess=owner
            )
            recommendations, untuned = self._remarks(
                target, state, gate, self._recommendations, owner=not nested
            )
            result = self._build_result(
                state, baseline_score, baseline_snapshot, gate, recommendations, untuned
            )
            if self.verbose:
                logger.info("[%s] %r", self.strategy_name, result)
            return result
        except BaseException as exc:
            self._abandon(target, baseline_snapshot, state, baseline_score, exc)
            raise

    @contextlib.contextmanager
    def _owned_run(
        self, train: GoldenDataset, target: OptimizableAgent, *, begin: bool = True
    ) -> Iterator[bool]:
        """Own a fresh evaluation cache and this run's budget, unless they were injected.

        Yields whether this call opened the run. A cache or a run injected by a
        pipeline outlives the call and is left alone.
        """
        owns_cache = self.cache_evaluations and self._eval_cache is None
        if owns_cache:
            self._eval_cache = {}
            self._cache_pins = {}
        self._run_started_at = time.perf_counter()
        owns_run = False
        try:
            owns_run = self._begin_run(train, target) if begin else False
            yield owns_run
        finally:
            if owns_cache:
                self._eval_cache = None
                self._cache_pins = {}
            if owns_run:
                self._end_run()

    def _measure_baseline(
        self, target: OptimizableAgent, train: GoldenDataset, *, constraints: bool, probe: bool
    ) -> tuple[EvaluationReport, list[float | None] | None]:
        """The untuned agent's report and rows, the constraint baseline, and the noise probe."""
        report = self._evaluate_baseline(target, train)
        rows = row_scores(report)
        if constraints:
            self._constraint_base = self._constraint_baseline(report)
        if self._for_cost:
            check_costs(row_costs(report), report)
        if probe:
            rows = self._probe_nondeterminism(target, train, report, rows)
        if constraints:  # not a stage's: it is lent the pipeline's
            self._untuned_rows = rows
        return report, rows

    def _probe_nondeterminism(
        self,
        target: OptimizableAgent,
        train: GoldenDataset,
        report: EvaluationReport,
        rows: list[float | None] | None,
    ) -> list[float | None] | None:
        """:meth:`_detect_nondeterminism`, where a budget spent on the re-run ends the search."""
        try:
            return self._detect_nondeterminism(target, train, report, rows)
        except _BudgetStop as stop:
            logger.warning("[%s] %s", self.strategy_name, stop)
            return rows

    def _search_within_budget(
        self, target: OptimizableAgent, train: GoldenDataset, state: _SearchState
    ) -> None:
        """:meth:`_search`, ended by a run budget: the best so far goes to the final check."""
        try:
            self._search(target, train, state)
        except _BudgetStop as stop:
            logger.warning("[%s] %s", self.strategy_name, stop)

    def _disarm_budget(self) -> None:
        """The search is over: the final check is always allowed to finish."""
        if self._budget is not None:
            self._budget.armed = False

    def _conclude(
        self,
        target: OptimizableAgent,
        train: GoldenDataset,
        holdout: GoldenDataset | None,
        auto: bool,
        baseline_report: EvaluationReport,
        baseline_rows: list[float | None] | None,
        state: _SearchState,
        *,
        assess: bool,
    ) -> _ValidationGate:
        """The final verdict, and the baseline back as the best when it discards the winner.

        Without ``assess`` (a pipeline stage, or one fold of a cross-validated
        run) the owner judges the result once, so no verdict is reached here.
        """
        if not assess:
            return _ValidationGate(assessed=False)
        gate = self._final_verdict(
            target, train, holdout, auto, state.baseline_snapshot, baseline_rows, state
        )
        if gate.discarded:
            state.best_config = {}
            state.best_score = baseline_report.score
            state.best_report = baseline_report
            state.best_costs = state.baseline_costs
        return gate

    def _remarks(
        self,
        target: OptimizableAgent,
        state: _SearchState,
        gate: _ValidationGate,
        recommendations: list[str],
        *,
        owner: bool,
    ) -> tuple[list[str], list[str]]:
        """``(the result's recommendations, its untuned parameters)``."""
        untuned = self._untuned(self._tunable_names(target), state.history, state.baseline_snapshot)
        notes = [*recommendations, *gate.notes]
        if owner:
            notes.extend(self._run_notes())
            if untuned:
                notes.append(self._warn_untuned(untuned))
        notes.extend(self._suggest_tools(target, state))
        return notes, untuned

    # -- run lifecycle -----------------------------------------------------------

    def _require_tunable(self, target: OptimizableAgent) -> None:
        """Refuse an empty search space before a single evaluation is spent."""
        if getattr(self, "allow_empty_search", False):
            return
        try:
            names = self._tunable_names(target)
        except Exception:  # a custom strategy's own enumeration; let the run decide
            return
        if names:
            return
        space = target.search_space
        declared = ", ".join(space.names) or "none"
        raise NoTunableParametersError(
            f"{self.strategy_name}: nothing to optimize. This strategy found no parameter of "
            f"{target.name!r} it can vary (parameters present: {declared}; "
            f"{len(space.optimizable())} writable). Declare the knobs with parameters=[...] "
            "or components={...}, give a parameter candidates/bounds, or pick a strategy "
            "whose proposers cover its kind (allow_empty_search=True returns the baseline "
            "instead). Nothing was evaluated."
        )

    def _begin_run(self, train: GoldenDataset, target: OptimizableAgent | None = None) -> bool:
        """Open this run's budget and trial log, unless a pipeline injected them."""
        if getattr(self, "_budget", None) is not None:
            return False
        limit = getattr(self, "max_agent_calls", None)
        if limit is not None and limit < len(train):
            raise BudgetExhaustedError(
                f"max_agent_calls={limit} cannot cover one pass over the {len(train)} training "
                "rows, so not even the baseline could be measured. Nothing was run."
            )
        self._budget = _Budget(
            max_agent_calls=limit,
            max_seconds=getattr(self, "max_seconds", None),
            max_tokens=getattr(self, "max_tokens", None),
            max_cost=getattr(self, "max_cost", None),
            started_at=self._run_started_at,
            cancel=_CANCEL.get(),
        )
        try:
            path = getattr(self, "checkpoint_path", None)
            self._checkpoint = (
                _Checkpoint(path, self.strategy_name, self._run_fingerprint(train, target))
                if path is not None
                else None
            )
        except BaseException:
            # The run never started: leave no running budget or half-open state for the next call.
            self._end_run()
            raise
        self._trial_rows = []
        return True

    def _run_fingerprint(
        self, train: GoldenDataset, target: OptimizableAgent | None
    ) -> dict[str, str]:
        """What a checkpoint must have been written against to be resumable here."""
        mark: dict[str, str] = {}
        try:
            mark["dataset"] = train.fingerprint()
        except Exception:
            pass
        metrics = getattr(self.harness, "metrics", None)
        if metrics:
            names = ",".join(str(getattr(m, "name", m)) for m in metrics)
            mark["metrics"] = f"{names}|{getattr(self.harness, 'primary_metric', '')}"
        tag = getattr(self, "checkpoint_tag", None)
        if tag is not None:
            mark["checkpoint_tag"] = str(tag)
        try:
            mark["harness"] = harness_signature(self.harness)
        except Exception:
            pass
        if target is not None:
            name = getattr(target, "name", None)
            if isinstance(name, str) and name:
                mark["agent"] = name
            try:
                space = [
                    [p.name, str(getattr(p.kind, "value", p.kind)), bool(p.optimizable)]
                    for p in target.parameters
                ]
                mark["search_space"] = hashlib.sha256(
                    json.dumps(sorted(space)).encode()
                ).hexdigest()[:12]
            except Exception:
                pass
        return mark

    def _end_run(self) -> None:
        self._workers = None
        self._budget = None
        self._checkpoint = None
        self._trial_rows = None

    def _note_candidate(self, rows: Sequence[float | None] | None, complete: bool) -> None:
        """Keep a measured candidate's per-row scores for the final verdict.

        The training-row verdict tests the *best of all candidates*, so it
        needs what every one of them scored on those rows. A candidate without
        usable rows (an incomplete trial, a hand-built report) is kept as
        ``None`` and counted against the level instead.
        """
        log = getattr(self, "_trial_rows", None)
        if log is None:
            return
        log.append(tuple(rows) if rows is not None and complete else None)

    def _selection_adjusted(
        self,
        comparison: PairedComparison,
        incumbent: Sequence[float | None],
        challenger: Sequence[float | None],
        exclude: frozenset[int],
        n_comparisons: int,
    ) -> tuple[PairedComparison, float, str]:
        """Correct the winner's training-row test for having been selected.

        Returns ``(comparison, alpha used, a sentence for the notes)``.
        """
        kept, family, untracked = self._selection_family(incumbent, challenger, exclude)
        best = [challenger[i] - incumbent[i] for i in kept]  # type: ignore[operator]
        if self._for_cost or not family:
            # A margin is not tested by flipping signs, and that needs every candidate's rows.
            alpha_used = self.alpha / n_comparisons
            sentence = (
                f" The search compared {n_comparisons} candidate configurations on these rows, "
                f"so the test ran at alpha={self.alpha:g}/{n_comparisons}={alpha_used:.2g} "
                f"(reported as a Bonferroni-adjusted p-value; unadjusted "
                f"p={comparison.p_value:.4g})."
            )
            if self._for_cost:
                needed = min_rows_for_margin(alpha_used, self.margin)
                if comparison.n_rows < needed:
                    sentence += f" Beside that many it takes at least {needed} rows."
            return (
                self._selected(comparison, min(1.0, comparison.p_value * n_comparisons)),
                alpha_used,
                sentence,
            )
        untracked = min(untracked, n_comparisons)
        alpha_used = self.alpha / (1 + untracked)
        adjusted = max(
            comparison.p_value,
            selection_adjusted_p_value(best, family, seed=self._stat_seed),
        )
        sentence = (
            f" The winner was the best of {n_comparisons} candidate configurations compared on "
            f"these rows, so its p-value is adjusted for that selection (max-statistic "
            f"sign-flip test; unadjusted p={comparison.p_value:.4g})."
        )
        if untracked:
            sentence += (
                f" {untracked} trial(s) had no complete per-row results, so the level was "
                f"alpha={self.alpha:g}/{1 + untracked}={alpha_used:.2g}."
            )
        return (
            self._selected(comparison, min(1.0, adjusted * (1 + untracked))),
            alpha_used,
            sentence,
        )

    def _selection_family(
        self,
        incumbent: Sequence[float | None],
        challenger: Sequence[float | None],
        exclude: frozenset[int],
    ) -> tuple[list[int], list[list[float]], int]:
        """``(rows compared, every tracked candidate's deltas on them, untracked trials)``."""
        kept = [
            i
            for i, (a, b) in enumerate(zip(incumbent, challenger, strict=True))
            if i not in exclude and a is not None and b is not None
        ]
        family: list[list[float]] = []
        untracked = 0
        for rows in getattr(self, "_trial_rows", None) or []:
            if rows is None or len(rows) != len(incumbent):
                untracked += 1
                continue
            family.append(
                [
                    (value - base) if value is not None and base is not None else 0.0
                    for value, base in ((rows[i], incumbent[i]) for i in kept)
                ]
            )
        return kept, family, untracked

    def _selection_mde(
        self,
        comparison: PairedComparison,
        incumbent: Sequence[float | None],
        challenger: Sequence[float | None],
        exclude: frozenset[int],
        n_comparisons: int,
    ) -> float | None:
        """The smallest gain the selection-adjusted check could have confirmed.

        The counterpart of :meth:`_selection_adjusted` for
        ``min_detectable_effect``: the same family, the same level.
        """
        kept, family, untracked = self._selection_family(incumbent, challenger, exclude)
        if not family:
            # The verdict divided the level by the number of candidates.
            return min_detectable_effect(comparison.n_rows, self.alpha / n_comparisons)
        untracked = min(untracked, n_comparisons)
        return selection_adjusted_min_detectable_effect(
            family, len(kept), self.alpha / (1 + untracked), seed=self._stat_seed
        )

    @staticmethod
    def _selected(comparison: PairedComparison, p_value: float) -> PairedComparison:
        """``comparison`` with a selection-adjusted p-value.

        The level stays ``alpha`` -- the adjustment goes into the p-value --
        so ``decidable`` still means "this many rows could show significance"
        (dividing the level instead made a comparison *un*decidable, and so
        acceptable on its point estimate, the more candidates had been tried).
        The interval is dropped when the adjustment changed the p-value: it
        was computed for one pre-chosen candidate, and next to an adjusted
        p-value it would contradict the verdict by excluding zero.
        """
        if p_value > comparison.p_value + 1e-12:
            return dataclasses.replace(comparison, p_value=p_value, ci_low=None, ci_high=None)
        return dataclasses.replace(comparison, p_value=p_value)

    def _run_notes(self) -> list[str]:
        """Run-level remarks for the result: a skipped hold-out, a spent budget."""
        notes: list[str] = []
        for note in (getattr(self, "_holdout_note", ""), getattr(self, "_margin_note", "")):
            if note:
                notes.append(note)
        budget = getattr(self, "_budget", None)
        if budget is not None and budget.reason:
            note = (
                f"Budget: the search stopped early at {budget.reason}. The final check ran on "
                "the best configuration found so far; parameters not reached are listed as "
                "untuned."
            )
            logger.warning("[%s] %s", self.strategy_name, note)
            notes.append(note)
        return notes

    def _out_of_budget(self, state: _SearchState) -> bool:
        """Whether the search must stop: trial budget or a run budget is spent.

        Also where a cancelled ``aoptimize()`` stops a search that is not
        running rows (every candidate a cache hit, a harness that is not an
        :class:`EvaluationHarness`): it raises ``asyncio.CancelledError``.
        """
        budget = getattr(self, "_budget", None)
        if budget is not None:
            budget.check_cancelled()
        if len(state.history) >= self.max_evals:
            return True
        return bool(budget is not None and budget.exhausted())

    def _evaluate_pass(self, target: OptimizableAgent, dataset: GoldenDataset) -> EvaluationReport:
        """One real pass over ``dataset``, counted against the run budgets.

        The budgets are enforced between *rows*: when one runs out mid-pass
        the pass is abandoned (:class:`_BudgetStop`) and never scored. A
        harness that is not an :class:`EvaluationHarness` (a wrapper, a stub)
        does not report rows, so its passes are counted whole afterwards.
        """
        budget = getattr(self, "_budget", None)
        if budget is None:
            return self.harness.evaluate(target, dataset)
        guard = _PassGuard(budget)
        with row_guard(guard):
            report = self.harness.evaluate(target, dataset)
        if guard.rows == 0:
            with budget.lock:  # candidates measured in parallel share one budget
                budget.account(report)
        return report

    # -- parallel candidates -----------------------------------------------------------

    def _worker_agents(self, target: OptimizableAgent) -> list[OptimizableAgent]:
        """Independent copies of the agent, built once per run by ``agent_factory``."""
        existing: list[OptimizableAgent] | None = getattr(self, "_workers", None)
        if existing is not None:
            return existing
        assert self.agent_factory is not None
        needed = set(target.snapshot())
        workers: list[OptimizableAgent] = []
        for _ in range(self.candidate_workers):
            worker = wrap(self.agent_factory())
            missing = sorted(needed - set(worker.snapshot()))
            if missing:
                raise ValueError(
                    "agent_factory returned an agent without the parameter(s) "
                    f"{missing}; it must build the same agent as the one being optimized"
                )
            workers.append(worker)
        self._workers = workers
        return workers

    def _prefetch(
        self,
        target: OptimizableAgent,
        state: _SearchState,
        configs: Sequence[dict[str, Any]],
        dataset: GoldenDataset,
    ) -> None:
        """Measure ``configs`` concurrently, on copies of the agent, into the cache.

        Candidates cannot share one mutable agent, so this needs
        ``agent_factory``. The search itself is unchanged: it then asks for
        each configuration in turn and finds it already measured. Used only
        for a deterministic target (a repeated measurement must be a fresh
        draw) with evaluation caching on; anything that cannot be prepared
        here is simply measured in the ordinary way afterwards.
        """
        if not self._can_prefetch():
            return
        # Proposers read the live agent's values, so it is left exactly as it was found.
        entry = target.snapshot()
        try:
            jobs = self._prefetch_jobs(
                target, configs, dataset, self.max_evals - len(state.history)
            )
        finally:
            target.restore(entry)
        if len(jobs) < 2:
            return
        workers = self._worker_agents(target)
        reports = self._measure_on(workers, [live for _, live in jobs], dataset)
        if any(not same(entry[name], value) for name, value in target.snapshot().items()):
            raise ValueError(
                "agent_factory returned an agent that shares state with the one being "
                "optimized: writing a candidate to a copy changed the original. Each call "
                "must build an independent agent."
            )
        try:
            for (config, _), report in zip(jobs, reports, strict=True):
                if report is not None:
                    apply_over(target, self._current_baseline, config)
                    self._store_report(target, dataset, report)
        finally:
            target.restore(entry)

    def _can_prefetch(self) -> bool:
        """Whether candidates may be measured ahead: copies, cached, deterministic."""
        return not (
            getattr(self, "agent_factory", None) is None
            or self._fresh_measurements()
            or getattr(self, "_eval_cache", None) is None
            or not getattr(self, "cache_evaluations", False)
        )

    def _prefetch_jobs(
        self,
        target: OptimizableAgent,
        configs: Sequence[dict[str, Any]],
        dataset: GoldenDataset,
        room: int,
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """The candidates worth measuring ahead, each with the agent state it writes."""
        jobs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        seen: set[str] = set()
        for config in configs:
            if len(jobs) >= room:
                break
            try:
                apply_over(target, self._current_baseline, config)
            except (ParameterWriteError, ConfigApplyError):
                continue  # recorded as a failed candidate when its turn comes
            key = self._cache_key(target, dataset)
            if key is None or key in seen or self._cached_report(target, dataset) is not None:
                continue
            seen.add(key)
            jobs.append((config, target.snapshot()))
        return jobs

    def _measure_on(
        self,
        workers: list[OptimizableAgent],
        states: list[dict[str, Any]],
        dataset: GoldenDataset,
    ) -> list[EvaluationReport | None]:
        """One pass per agent state, each on whichever worker is free (``None``: not run)."""
        idle: queue.SimpleQueue[OptimizableAgent] = queue.SimpleQueue()
        for worker in workers:
            idle.put(worker)

        def run_on_idle_worker(live_state: dict[str, Any]) -> EvaluationReport | None:
            worker = idle.get()
            try:
                worker.restore(live_state)
                return self._evaluate_pass(worker, dataset)
            except (_BudgetStop, ParameterWriteError, ConfigApplyError):
                return None
            finally:
                idle.put(worker)

        with ThreadPoolExecutor(max_workers=len(workers)) as pool:
            return list(pool.map(run_on_idle_worker, states))

    # -- constraints -----------------------------------------------------------------

    def _constraint_baseline(self, report: EvaluationReport) -> dict[str, float]:
        """The untuned agent's value for every constrained measure."""
        base: dict[str, float] = {}
        for name in getattr(self, "constraints", None) or {}:
            value = measure(report, name)
            if value is None:
                raise ValueError(
                    f"constraint {name!r} cannot be checked: {why_unmeasured(report, name)}"
                )
            base[name] = value
        return base

    def _constraint_violations(self, reports: Sequence[EvaluationReport]) -> list[str]:
        """Which constraints a measured candidate breaks (empty: none, or none set)."""
        constraints = getattr(self, "constraints", None)
        base = getattr(self, "_constraint_base", None)
        if not constraints or base is None:
            return []
        broken: list[str] = []
        for name, (op, limit, relative) in constraints.items():
            values = [v for v in (measure(r, name) for r in reports) if v is not None]
            if not values:
                broken.append(f"{name} was not reported by this trial")
                continue
            value = sum(values) / len(values)
            bound = limit * base[name] if relative else limit
            holds = value <= bound + 1e-12 if op == "<=" else value >= bound - 1e-12
            if not holds:
                against = f"{limit:g} x baseline {base[name]:.4g}" if relative else f"{limit:g}"
                broken.append(f"{name} {value:.4g} is not {op} {against}")
        return broken

    # -- cross-validated verification ---------------------------------------------

    def _wants_cv(self, nested: bool, val_dataset: GoldenDataset | None) -> bool:
        return (
            getattr(self, "verify", "holdout") == "cv"
            and not nested
            and not getattr(self, "_cv_inner", False)
            and val_dataset is None
        )

    def _optimize_cv(self, target: OptimizableAgent, dataset: GoldenDataset) -> OptimizationResult:
        """Search on all the rows; verify by cross-fitting (``verify="cv"``).

        A golden set too small to give up a useful hold-out can still be
        checked on rows the search never saw: cut it into ``cv_folds`` parts,
        run the *whole search* on all but one part, and score that search's
        winner against the untuned agent on the part it never saw. Each row is
        held out exactly once, so the pooled per-row deltas cover the whole
        set, and none of them was available to the search that produced the
        configuration it is scored under. The paired test on those pooled
        deltas is the verdict.

        What is verified is the **search procedure** on this agent and data:
        "tuning this way yields a configuration that does better on unseen
        rows". The configuration applied is the one the same procedure finds
        on all the rows. ``cv_agreement`` says how many folds arrived at that
        same configuration. Cost: ``cv_folds + 1`` searches.
        """
        if not dataset:
            raise ValueError("Cannot optimize against an empty dataset")
        folds = self._cv_folds_of(dataset)
        self._require_tunable(target)
        self._rng = random.Random(self.seed)
        self._demo_rows = {}
        self._holdout_note = ""
        self._check_margin(len(dataset) - max(map(len, folds)), len(dataset), proof=True)
        with self._owned_run(dataset, target):
            return self._cross_validate(target, dataset, folds)

    def _cv_folds_of(self, dataset: GoldenDataset) -> list[list[int]]:
        """Row indices of each fold; rows with the same input always share one."""
        k = self.cv_folds
        if len(dataset) < 2 * k:
            raise ValueError(
                f"verify='cv' with cv_folds={k} needs at least {2 * k} rows, got {len(dataset)}"
            )
        try:
            return dataset.fold_indices(k, seed=self._stat_seed, group_by=input_of)
        except ValueError:
            distinct = len({stable(example.inputs) for example in dataset})
            raise ValueError(
                f"verify='cv' with cv_folds={k} cannot keep repeated inputs apart: the "
                f"{len(dataset)} rows have only {distinct} distinct input(s), so some fold "
                "would test on overlapping inputs. Deduplicate the golden set "
                "(GoldenDataset.duplicates()) or lower cv_folds."
            ) from None

    def _cross_validate(
        self, target: OptimizableAgent, dataset: GoldenDataset, folds: list[list[int]]
    ) -> OptimizationResult:
        started = self._run_started_at
        baseline_snapshot: dict[str, Any] | None = None
        baseline_score = 0.0
        trials: list[Trial] = []
        partial = _SearchState({}, 0.0, None, {}, trials)
        try:
            baseline_snapshot = target.snapshot()
            baseline_report = self._evaluate_baseline(target, dataset)
            baseline_score = baseline_report.score
            if self._for_cost:
                check_costs(row_costs(baseline_report), baseline_report)
            self._cv_costs = ([], [])
            baseline_costs = self._costs([baseline_report])
            baseline_rows = self._probe_nondeterminism(
                target, dataset, baseline_report, row_scores(baseline_report)
            )
            self._cv_inner = True
            try:
                untuned, tuned, fold_configs, complete = self._measure_folds(
                    target,
                    dataset,
                    folds,
                    baseline_snapshot,
                    baseline_rows,
                    trials,
                    baseline_costs,
                )
                target.restore(baseline_snapshot)
                # The configuration to ship: the same search, on every row.
                self._trial_rows = []
                final = self.optimize(target, dataset)
            finally:
                self._cv_inner = False
            self._disarm_budget()
            return self._cv_result(
                target,
                final,
                baseline_snapshot,
                baseline_score,
                untuned,
                tuned,
                fold_configs,
                complete,
                len(trials),
                started,
            )
        except BaseException as exc:
            self._merge_interrupted_fold(partial, exc)
            self._abandon(target, baseline_snapshot, partial, baseline_score, exc)
            raise

    @staticmethod
    def _merge_interrupted_fold(partial: _SearchState, exc: BaseException) -> None:
        interrupted = detach_partial(exc)
        if isinstance(interrupted, OptimizationResult):
            adopt_trials(partial, interrupted)
            partial.best_config = dict(interrupted.rejected_config)

    def _measure_folds(
        self,
        target: OptimizableAgent,
        dataset: GoldenDataset,
        folds: list[list[int]],
        snapshot: dict[str, Any],
        baseline_rows: Sequence[float | None] | None,
        trials: list[Trial],
        baseline_costs: Sequence[float | None] | None = None,
    ) -> tuple[list[float | None], list[float | None], list[dict[str, Any]], bool]:
        untuned: list[float | None] = []
        tuned: list[float | None] = []
        configs: list[dict[str, Any]] = []
        examples = list(dataset)
        for number, test_indices in enumerate(folds, start=1):
            if self._budget is not None and self._budget.exhausted():
                break
            held = set(test_indices)
            train = GoldenDataset(e for i, e in enumerate(examples) if i not in held)
            test = GoldenDataset(examples[i] for i in test_indices)
            target.restore(snapshot)
            if self.verbose:
                logger.info(
                    "[%s] cross-validation fold %d/%d: searching on %d rows, testing on %d",
                    self.strategy_name,
                    number,
                    self.cv_folds,
                    len(train),
                    len(test),
                )
            found = self.optimize(target, train)
            trials.extend(found.history)
            configs.append(dict(found.best_config))
            try:
                before, after = self._cv_fold_rows(
                    target,
                    snapshot,
                    found.best_config,
                    test,
                    test_indices,
                    baseline_rows,
                    None if baseline_costs is None else [baseline_costs[i] for i in test_indices],
                )
            except _BudgetStop as stop:
                logger.warning("[%s] %s", self.strategy_name, stop)
                break
            if before is None or after is None:
                break
            untuned.extend(before)
            tuned.extend(after)
        return untuned, tuned, configs, len(untuned) == len(dataset)

    def _cv_fold_rows(
        self,
        target: OptimizableAgent,
        snapshot: dict[str, Any],
        config: dict[str, Any],
        test_part: GoldenDataset,
        test_indices: Sequence[int],
        baseline_rows: Sequence[float | None] | None,
        baseline_costs: Sequence[float | None] | None = None,
    ) -> tuple[list[float | None] | None, list[float | None] | None]:
        """``(untuned rows, tuned rows)`` for one held-out fold; leaves the baseline applied."""
        if not config:
            # Nothing found on this fold: it would ship the untuned agent, so every delta is zero.
            if baseline_rows is None:
                return None, None
            rows = [baseline_rows[i] for i in test_indices]
            self._note_fold_costs(baseline_costs, baseline_costs)
            return list(rows), list(rows)
        if self._fresh_measurements() or baseline_rows is None:
            tuned_reports, untuned_reports = self._paired_passes(
                target, snapshot, config, test_part
            )
            self._note_fold_costs(self._costs(untuned_reports), self._costs(tuned_reports))
            return self._rows_of(untuned_reports), self._rows_of(tuned_reports)
        report = self._measure_config(target, snapshot, config, test_part)
        target.restore(snapshot)
        self._note_fold_costs(baseline_costs, self._costs([report]))
        return [baseline_rows[i] for i in test_indices], row_scores(report)

    def _note_fold_costs(
        self, untuned: Sequence[float | None] | None, tuned: Sequence[float | None] | None
    ) -> None:
        """Keep what a held-out fold's runs cost, for the verdict on every fold together."""
        if untuned is not None and tuned is not None:
            self._cv_costs[0].extend(untuned)
            self._cv_costs[1].extend(tuned)

    def _cv_result(
        self,
        target: OptimizableAgent,
        final: OptimizationResult,
        baseline_snapshot: dict[str, Any],
        baseline_score: float,
        untuned: list[float | None],
        tuned: list[float | None],
        fold_configs: list[dict[str, Any]],
        complete: bool,
        n_fold_trials: int,
        started: float,
    ) -> OptimizationResult:
        """Turn the pooled held-out deltas into the run's verdict."""
        k = self.cv_folds
        comparison = (
            self._compare(untuned, tuned, repeats=self._repeats(), interval=True)
            if complete and untuned
            else None
        )
        costs = self._cost_change(*self._cv_costs)
        confirmed = bool(
            comparison is not None
            and comparison.significant
            and self._passes(comparison)
            and (not self._for_cost or self._cost_objection(comparison, costs) is None)
        )
        applied = dict(final.best_config)
        agreement = fold_agreement(fold_configs, applied)
        notes = [
            f"Cross-validation: {k} extra searches ({n_fold_trials} trials) on {k} train/test "
            "cuts of the golden set; each row was scored once under a configuration found "
            "without it."
        ]
        cv_untuned, cv_tuned = paired_means(untuned, tuned)
        changes: dict[str, Any] = {}
        reason = ""
        inconclusive = False
        if not applied:
            notes.append("The search on all rows found no configuration to apply.")
        elif not confirmed:
            target.restore(baseline_snapshot)
            reason, inconclusive = self._cv_rejection(comparison, complete, costs)
            notes.append(
                f"Cross-validation: {reason}"
                + (f" ({comparison.describe()})" if comparison is not None else "")
                + ", so the configuration found on all rows was NOT applied."
            )
            logger.warning("[%s] %s", self.strategy_name, notes[-1])
            changes.update(
                best_config={},
                best_score=baseline_score,
                rejected_config=applied,
                validation_rejected=True,
                best_cost=final.baseline_cost,
            )
        else:
            assert comparison is not None and agreement is not None
            notes.append(
                f"Cross-validation confirmed the search: {comparison.describe()}. "
                f"{agreement:.0%} of the folds arrived at the configuration applied here; the "
                "verified gain is that of tuning this way, measured on rows each search had "
                "not seen."
            )
        recommendations = [*final.recommendations, *notes, *self._run_notes()]
        mde = self._mde(comparison) if comparison is not None else None
        if costs is not None:
            changes["validation_baseline_cost"] = costs.before
            changes["validation_cost"] = costs.after
            changes["cost_p_value"] = costs.p_value
        return dataclasses.replace(
            final,
            baseline_score=baseline_score,
            baseline_config=dict(baseline_snapshot),
            recommendations=dedup(recommendations),
            duration_seconds=time.perf_counter() - started,
            validation_score=cv_tuned if applied else cv_untuned,
            validation_baseline_score=cv_untuned,
            validation_complete=complete,
            significant=confirmed,
            **comparison_fields(comparison),
            alpha=self.alpha,
            significance_basis="held_out_cv",
            rejected_reason=reason,
            inconclusive=inconclusive,
            min_detectable_effect=mde,
            min_detectable_effect_adjusted=mde,  # one pooled comparison: nothing was selected
            n_comparisons=1,
            alpha_corrected=self.alpha,
            nondeterministic=self._nondeterministic,
            repeats=self._repeats(),
            **self._spend_fields(),
            baseline_fingerprint=fingerprint(baseline_snapshot),
            cv_folds=k,
            cv_agreement=agreement,
            **changes,
        )

    def _cv_rejection(
        self,
        comparison: PairedComparison | None,
        complete: bool,
        costs: _CostChange | None,
    ) -> tuple[str, bool]:
        """``(why the cross-validated gain was not confirmed, whether that is inconclusive)``."""
        if not complete:
            return "cross-validation did not finish (budget, or rows lost to failures)", False
        if self._for_cost and comparison is not None:
            refusal = self._cost_refusal(comparison, costs, "under cross-validation")
            return refusal[1:] if refusal else ("too few rows to tell", True)
        if comparison is not None and comparison.delta > self.min_improvement:
            return "inconclusive under cross-validation (gain not significant)", True
        return "no gain under cross-validation", False

    def _spend_fields(self, *, in_flight: bool = False) -> dict[str, Any]:
        """What the run spent, for a result. ``in_flight`` counts rows interrupted mid-call."""
        budget = getattr(self, "_budget", None)
        if budget is None:
            return {"agent_calls": 0, "usage": {}, "budget_exhausted": ""}
        calls = budget.agent_calls + budget.in_flight if in_flight else budget.agent_calls
        return {
            "agent_calls": calls,
            "usage": dict(budget.usage),
            "budget_exhausted": budget.reason,
        }

    def _verdict_reserve(self, train: GoldenDataset, holdout: GoldenDataset | None) -> int:
        """Agent calls the final check will make (retries aside)."""
        fresh = self._fresh_measurements()
        if holdout is not None:
            return len(holdout) * 2 * (self._repeats() if fresh else 1)
        return len(train) * 2 * self._repeats() if fresh else 0

    def _abandon(
        self,
        target: OptimizableAgent,
        baseline_snapshot: dict[str, Any] | None,
        state: _SearchState | None,
        baseline_score: float,
        exc: BaseException,
    ) -> None:
        """Leave the agent as it was given, and hand back what was learned.

        Called when anything -- ``Ctrl-C`` included -- escapes ``optimize``.
        Every trial writes its candidate onto the caller's live agent, so
        without this an interrupted run left whichever candidate was being
        measured applied, and threw the history away.
        """
        if baseline_snapshot is None:
            return
        restore_failed = False
        try:
            target.restore(baseline_snapshot)
        except Exception:  # the original exception is the one to surface
            restore_failed = True
            logger.error(
                "[%s] could not restore the agent after %s; it may hold a candidate "
                "configuration",
                self.strategy_name,
                type(exc).__name__,
                exc_info=True,
            )
        earlier = getattr(exc, "partial_result", None)
        if earlier is not None:
            # A nested stage already attached a more complete one.
            if restore_failed and isinstance(earlier, OptimizationResult):
                earlier.restore_failed = True
            return
        try:
            history = list(state.history) if state is not None else []
            found = dict(state.best_config) if state is not None else {}
            partial = OptimizationResult(
                best_config={},
                best_score=baseline_score,
                baseline_score=baseline_score,
                baseline_config=dict(baseline_snapshot),
                history=history,
                recommendations=[
                    (
                        f"Interrupted by {type(exc).__name__}: the agent could NOT be restored "
                        "to the configuration it started with (restore_failed=True) and may "
                        "still hold a candidate; check it against baseline_config before "
                        "using it. "
                        if restore_failed
                        else f"Interrupted by {type(exc).__name__}: the agent was restored to "
                        "the configuration it started with. "
                    )
                    + "rejected_config holds the best configuration found so far; it has NOT "
                    "been through the final check."
                ],
                duration_seconds=time.perf_counter() - self._run_started_at,
                rejected_config=found,
                significant=False,
                alpha=getattr(self, "alpha", None),
                nondeterministic=bool(getattr(self, "_nondeterministic", False)),
                rejected_reason=f"interrupted ({type(exc).__name__})",
                **self._spend_fields(in_flight=True),
                interrupted=type(exc).__name__,
                restore_failed=restore_failed,
                baseline_fingerprint=fingerprint(baseline_snapshot),
            )
            exc.partial_result = partial  # type: ignore[attr-defined]
        except Exception:  # an exception type that takes no attributes
            logger.debug("could not attach a partial result", exc_info=True)

    def _build_result(
        self,
        state: _SearchState,
        baseline_score: float,
        baseline_snapshot: dict[str, Any],
        gate: _ValidationGate,
        recommendations: list[str],
        untuned: list[str],
    ) -> OptimizationResult:
        """Assemble the result, carrying the verdict's evidence alongside the scores."""
        comparison = gate.comparison
        significant: bool | None = None
        if gate.assessed:
            significant = bool(comparison is not None and comparison.significant)
            if gate.discarded:
                significant = False
        return OptimizationResult(
            best_config=state.best_config,
            best_score=state.best_score,
            baseline_score=baseline_score,
            baseline_config=baseline_snapshot,
            history=state.history,
            best_report=state.best_report,
            validation_score=gate.score,
            validation_complete=gate.complete,
            recommendations=recommendations,
            duration_seconds=time.perf_counter() - self._run_started_at,
            validation_baseline_score=gate.baseline_score,
            validation_rejected=gate.rejected,
            rejected_config=gate.rejected_config,
            significant=significant,
            **comparison_fields(comparison),
            repeats=self._repeats(),
            alpha=self.alpha,
            significance_basis=gate.basis,
            nondeterministic=self._nondeterministic,
            untuned_parameters=list(untuned),
            rejected_reason=gate.reason,
            min_detectable_effect=gate.mde,
            min_detectable_effect_adjusted=(
                gate.mde_adjusted if gate.mde_is_adjusted else gate.mde
            ),
            inconclusive=gate.inconclusive,
            n_comparisons=gate.n_comparisons,
            alpha_corrected=gate.alpha_used,
            **self._spend_fields(),
            baseline_fingerprint=fingerprint(baseline_snapshot),
            **self._cost_results(state, gate),
        )

    def _cost_results(self, state: _SearchState, gate: _ValidationGate) -> dict[str, Any]:
        """The result fields only a run for cost fills in."""
        if not self._for_cost:
            return {}
        untuned, best = cost_pair(state.baseline_costs, state.best_costs) or (None, None)
        held_out = gate.costs if gate.basis.startswith("held_out") else None
        return {
            "objective": "cost",
            "margin": self.margin,
            "baseline_cost": untuned,
            "best_cost": best,
            "validation_baseline_cost": None if held_out is None else held_out.before,
            "validation_cost": None if held_out is None else held_out.after,
            "cost_p_value": None if gate.costs is None else gate.costs.p_value,
        }

    # -- measurement mode --------------------------------------------------------

    def _resolve_holdout(
        self, dataset: GoldenDataset, val_dataset: GoldenDataset | None
    ) -> tuple[GoldenDataset, GoldenDataset | None, bool]:
        """Return ``(train, holdout, automatic)`` for this run.

        An explicit but empty ``val_dataset`` is an error rather than "no
        validation": treating it as absent would switch the gate off without a
        word, and the caller plainly meant to have one. One that shares inputs
        with the training rows is refused while the gate is on: the gate
        refuses any result checked on inputs the search saw, so the whole
        search would be spent for nothing.

        Without one, a hold-out too small to have power is not split off: with
        ten rows only a 50-point gain can be confirmed. Searching the whole set
        and correcting the training verdict for the candidates tried keeps more
        power *and* the false-positive rate; what it cannot do is catch a
        candidate fitted to these rows, and the result says so. When one input
        fills so much of the set that no grouped split keeps repeats apart, the
        plain split is used: it overlaps, and the gate then refuses to call
        anything verified on it.
        """
        self._holdout_note = ""
        if val_dataset is not None:
            if len(val_dataset) == 0:
                raise ValueError(
                    "val_dataset is empty, so the validation gate could not check anything. "
                    "Pass val_dataset=None to optimize without one."
                )
            shared = dataset.overlap(val_dataset) if self.validation_gate else []
            if shared:
                raise ValueError(
                    f"{len(shared)} of the {len(val_dataset)} val_dataset rows have an input "
                    "that is also in the training rows, so the validation gate could not "
                    "verify any result. Remove them from one side "
                    "(GoldenDataset.overlap() lists them), or pass validation_gate=False to "
                    "judge on the training rows instead."
                )
            return dataset, val_dataset, False
        fraction = self.holdout_fraction
        if fraction <= 0:
            return dataset, None, False
        n_holdout = int(round(len(dataset) * fraction))
        floor = self.min_holdout_rows
        if n_holdout < floor or len(dataset) - n_holdout < floor:
            return dataset, None, False
        if not self._holdout_has_power(n_holdout):
            self._holdout_note = (
                f"No automatic hold-out: {fraction:.0%} of {len(dataset)} rows is {n_holdout}, "
                f"which {self._holdout_shortfall(n_holdout)}. The winner was judged on the "
                "training rows, corrected for the number of candidates tried. For a check on "
                "unseen rows pass val_dataset, or give the golden set at least "
                f"{self._rows_for_auto_holdout()} rows."
            )
            return dataset, None, False
        train, holdout = dataset.split(1.0 - fraction, seed=self._stat_seed, group_by=input_of)
        if min(len(train), len(holdout)) < floor:
            train, holdout = dataset.split(1.0 - fraction, seed=self._stat_seed)
        logger.info(
            "[%s] no val_dataset given: holding out %d of %d rows for the final check",
            self.strategy_name,
            len(holdout),
            len(dataset),
        )
        return train, holdout, True

    def _divide(
        self, dataset: GoldenDataset, val_dataset: GoldenDataset | None
    ) -> tuple[GoldenDataset, GoldenDataset | None, bool]:
        """:meth:`_resolve_holdout`, with a warning where a side is too small for the margin."""
        train, holdout, auto = self._resolve_holdout(dataset, val_dataset)
        judged = holdout if holdout is not None and self.validation_gate else train
        self._check_margin(len(train), len(judged))
        return train, holdout, auto

    @staticmethod
    def _overlap_note(train: GoldenDataset, holdout: GoldenDataset) -> str:
        """Say so when held-out rows also appear in the training rows."""
        shared = train.overlap(holdout)
        if not shared:
            return ""
        return (
            f"Held-out leak: {len(shared)} of the {len(holdout)} held-out rows have an input "
            "that also appears in the training rows, so the held-out check is not on unseen "
            "data for them. Deduplicate the golden set (GoldenDataset.duplicates())."
        )

    def _holdout_has_power(self, n_holdout: int) -> bool:
        """Whether an automatic hold-out of this size could confirm ``holdout_mde``,
        or in a run for cost show that a score holds."""
        threshold = getattr(self, "holdout_mde", None)
        if threshold is None:
            return True
        if self._for_cost:
            return n_holdout >= min_rows_for_margin(self.alpha, self.margin)
        mde = min_detectable_effect(n_holdout, self.alpha)
        return mde is not None and mde <= threshold + 1e-12

    def _holdout_shortfall(self, n_holdout: int) -> str:
        """What a hold-out of this size could not have done."""
        if self._for_cost:
            needed = min_rows_for_margin(self.alpha, self.margin)
            return (
                f"could not show a loss to be smaller than {self.margin:g} (at least {needed} "
                "needed)"
            )
        mde = min_detectable_effect(n_holdout, self.alpha)
        gain = "no size at all" if mde is None else f"{mde:+.2f} or more"
        return (
            f"could only confirm a gain of {gain} (the threshold is "
            f"holdout_mde={self.holdout_mde:g})"
        )

    def _detect_nondeterminism(
        self,
        target: OptimizableAgent,
        dataset: GoldenDataset,
        baseline_report: EvaluationReport,
        baseline_rows: list[float | None] | None,
    ) -> list[float | None] | None:
        """Re-run the baseline once; if rows change, measure everything repeatedly.

        One measurement of a non-deterministic target is a sample, not a
        score: comparing one sample per configuration is how a knob with no
        effect at all came out "better" most of the time. Returns the baseline
        rows to seed the search with (averaged over both runs when they
        differed).
        """
        self._nondeterministic = False
        if self.repeats is not None:
            self._repeats_eff = self.repeats
            return baseline_rows
        self._repeats_eff = 1
        if not self.detect_nondeterminism or baseline_rows is None:
            return baseline_rows
        again = self._evaluate_pass(target, dataset)
        again_rows = row_scores(again)
        if again_rows is None or not rows_differ(baseline_rows, again_rows):
            return baseline_rows
        self._switch_to_repeats(baseline_rows, again_rows, "the unchanged baseline")
        return mean_rows([baseline_rows, again_rows])

    def _switch_to_repeats(
        self,
        first: Sequence[float | None],
        second: Sequence[float | None],
        what: str,
    ) -> None:
        """Record that the target is non-deterministic and measure accordingly."""
        changed = sum(
            1
            for a, b in zip(first, second, strict=False)
            if a is not None and b is not None and a != b
        )
        self._nondeterministic = True
        self._repeats_eff = DEFAULT_NONDETERMINISTIC_REPEATS
        logger.warning(
            "[%s] the target is non-deterministic: %d of %d rows scored differently on a "
            "second run of %s. Every comparison is now measured %d "
            "times per configuration (incumbent and challenger alternately); set repeats= "
            "to choose the count.",
            self.strategy_name,
            changed,
            len(first),
            what,
            self._repeats_eff,
        )

    def _may_reprobe(self) -> bool:
        """Whether a candidate about to be accepted should be measured again.

        The up-front probe only ever sees the *baseline*. A baseline at
        temperature 0 is deterministic while the temperature being searched is
        not, and a mildly noisy baseline passes the probe more often than not.
        So the first time a candidate would be accepted on a single
        measurement it is measured once more; if its rows moved, the run
        switches to repeated measurement from there on.
        """
        return (
            getattr(self, "repeats", None) is None
            and bool(getattr(self, "detect_nondeterminism", True))
            and not self._fresh_measurements()
        )

    def _repeats(self) -> int:
        return max(1, int(getattr(self, "_repeats_eff", 1) or 1))

    def _fresh_measurements(self) -> bool:
        """Whether each measurement must be a real re-run (never a cache hit)."""
        return bool(getattr(self, "_nondeterministic", False)) or self._repeats() > 1

    @property
    def _stat_seed(self) -> int:
        """Seed for resampling in the significance test and the automatic split.

        Fixed, and separate from the search RNG, so testing a candidate never
        perturbs which candidates are proposed next.
        """
        seed = getattr(self, "seed", 0)
        return seed if isinstance(seed, int) else 0

    def _passes(self, comparison: PairedComparison) -> bool:
        """The acceptance rule: a large enough gain that chance does not explain.

        Below the row count at which any outcome could be significant the test
        cannot decide; ``allow_small_sample`` then falls back to the point
        estimate (and the result reports the gain as unproven). In a run for
        cost that is a score no worse at all: so few rows cannot tell a loss
        within the margin from one beyond it.
        """
        if comparison.decidable:
            return comparison.significant
        if self._for_cost:
            enough = comparison.delta > -1e-12
        else:
            enough = comparison.delta > getattr(self, "min_improvement", 0.0)
        return enough and bool(getattr(self, "allow_small_sample", True))

    def _compare(
        self,
        incumbent: Sequence[float | None] | None,
        challenger: Sequence[float | None] | None,
        *,
        exclude: frozenset[int] = frozenset(),
        repeats: int = 1,
        interval: bool = False,
        alpha: float | None = None,
    ) -> PairedComparison | None:
        if incumbent is None or challenger is None or len(incumbent) != len(challenger):
            return None
        return compare_rows(
            incumbent,
            challenger,
            alpha=getattr(self, "alpha", 0.05) if alpha is None else alpha,
            min_effect=getattr(self, "min_improvement", 0.0),
            exclude=exclude,
            repeats=repeats,
            interval=interval,
            seed=self._stat_seed,
            margin=self._allowed_loss,
        )

    # -- searching for a cheaper configuration ------------------------------------

    @property
    def _for_cost(self) -> bool:
        return getattr(self, "objective", "score") == "cost"

    @property
    def _allowed_loss(self) -> float:
        """How much of its score a candidate may lose: the margin, in a run for cost."""
        return self.margin if self._for_cost else 0.0

    def _costs(self, reports: Sequence[EvaluationReport | None]) -> list[float | None] | None:
        """What each row's run cost, averaged over ``reports``; ``None`` in a run for score."""
        rows = [row_costs(report) for report in reports] if self._for_cost else []
        known = [each for each in rows if each is not None]
        return mean_rows(known) if known and len(known) == len(rows) else None

    def _check_margin(self, searched: int, judged: int, *, proof: bool = False) -> None:
        """Say what a run for cost cannot show on its rows, before anything is spent.

        ``searched`` is how many rows candidates are compared on and ``judged``
        how many the verdict is reached on, which with ``proof`` applies
        nothing on a point estimate.
        """
        lenient = bool(getattr(self, "allow_small_sample", True))
        # Few rows hold up a strict search as well as the verdict.
        n_rows = judged if lenient else min(judged, searched)
        self._margin_note = self._margin_shortfall(n_rows, lenient and not proof)
        if self._margin_note:
            logger.warning("[%s] %s", self.strategy_name, self._margin_note)

    def _margin_shortfall(self, n_rows: int, lenient: bool) -> str:
        if not self._for_cost or n_rows >= min_rows_for_margin(self.alpha, self.margin):
            return ""
        shown = smallest_margin(n_rows, self.alpha)
        kept = "only a candidate that scores significantly better on them can be kept"
        if lenient:
            kept = "a candidate that scores no worse on them is kept as unproven"
        return (
            f"Too few rows for the margin: {n_rows} row(s) cannot show a loss to be smaller than "
            f"{self.margin:g} (at least {min_rows_for_margin(self.alpha, self.margin)} needed"
            f"{'' if shown is None else f'; they can show {shown:.3f}'}), so {kept}. Add rows, "
            "or widen margin."
        )

    def _cost_change(
        self,
        untuned: Sequence[float | None] | None,
        tuned: Sequence[float | None] | None,
        *,
        candidates: int = 1,
    ) -> _CostChange | None:
        """What tuning did to the cost of a run, and the paired test that it fell.

        ``candidates`` is how many the winner was the cheapest of, on these rows.
        """
        pair = cost_pair(untuned, tuned) if self._for_cost else None
        if pair is None:
            return None
        p_value = saving_p_value(untuned or (), tuned or (), seed=self._stat_seed)
        return _CostChange(*pair, min(1.0, candidates * p_value))

    def _cost_refusal(
        self,
        comparison: PairedComparison,
        costs: _CostChange | None,
        where: str,
        *,
        caveats: str = "",
    ) -> _Refusal | None:
        """Why a winner found for its cost is not applied; ``None`` when it was
        shown to be cheaper, and its score to hold."""
        found = self._cost_objection(comparison, costs)
        if found is None:
            return None
        sentence, reason, inconclusive = found
        return (
            f"{sentence} So it was NOT applied.{caveats} Add rows, widen margin, or review "
            "OptimizationResult.rejected_config by hand.",
            f"{reason} {where}",
            inconclusive,
        )

    def _cost_objection(
        self, comparison: PairedComparison, costs: _CostChange | None
    ) -> _Refusal | None:
        if costs is None or math.isnan(costs.before) or math.isnan(costs.after):
            return "The cost of some of its runs is not known.", "cost unknown", False
        spent = f"A run costs {fmt_change(costs.before, costs.after)}"
        if not costs.after < costs.before:
            return f"{spent}: it is not cheaper.", "not cheaper", False
        if self._passes(comparison):
            if not comparison.decidable or costs.p_value <= self.alpha:
                return None
            return (
                f"{spent}, but a saving like that could be chance "
                f"(p={costs.p_value:.4g} at alpha={self.alpha:g}).",
                "saving not significant",
                True,
            )
        inconclusive = comparison.delta > -self.margin
        shown = "could not be shown to be" if inconclusive else "is not"
        return (
            f"{spent}, but its score {shown} within {self.margin:g} of the untuned agent's.",
            f"score {shown} within the margin",
            inconclusive,
        )

    def _excluded_rows(self, *states: dict[str, Any]) -> frozenset[int]:
        """Rows any few-shot block in these live states was built from.

        A demonstration copied from a row answers that row; scoring the block
        there measures the copy, not the agent. Rows excluded for either side
        are left out of both, so the comparison stays paired.
        """
        registry: dict[tuple[str, str], frozenset[int]] = getattr(self, "_demo_rows", {})
        if not registry:
            return frozenset()
        rows: set[int] = set()
        for state in states:
            for name, value in state.items():
                found = registry.get((name, value_key(value)))
                if found:
                    rows.update(found)
        return frozenset(rows)

    def _register_demo_rows(self, param: Parameter, ctx: ProposalContext) -> None:
        """Record which rows each proposed few-shot block was copied from."""
        demo_rows = getattr(ctx, "demo_rows", None)
        if not demo_rows:
            return
        registry = getattr(self, "_demo_rows", None)
        if registry is None:
            registry = self._demo_rows = {}
        for value, rows in demo_rows.items():
            registry[(param.name, value_key(value))] = frozenset(rows)

    def _measure_config(
        self,
        target: OptimizableAgent,
        snapshot: dict[str, Any],
        config: dict[str, Any],
        dataset: GoldenDataset,
    ) -> EvaluationReport:
        """A fresh, uncached pass of ``snapshot`` + ``config`` (re-run once if throttled)."""
        apply_over(target, snapshot, config)
        return self._evaluate_validation(target, dataset)

    def _paired_passes(
        self,
        target: OptimizableAgent,
        snapshot: dict[str, Any],
        config: dict[str, Any],
        dataset: GoldenDataset,
    ) -> tuple[list[EvaluationReport], list[EvaluationReport]]:
        """Measure ``config`` and the untuned agent alternately, ``repeats`` times each.

        Alternating -- tuned, untuned, tuned, ... -- rather than all of one and
        then all of the other keeps a drifting provider (load, a model update
        mid-run) from landing on one side of the comparison. Leaves the target
        at the untuned snapshot.
        """
        tuned: list[EvaluationReport] = []
        untuned: list[EvaluationReport] = []
        for _ in range(self._repeats()):
            tuned.append(self._measure_config(target, snapshot, config, dataset))
            untuned.append(self._measure_config(target, snapshot, {}, dataset))
        target.restore(snapshot)
        return tuned, untuned

    @staticmethod
    def _rows_of(reports: Sequence[EvaluationReport]) -> list[float | None] | None:
        rows = [row_scores(r) for r in reports]
        present = [r for r in rows if r is not None]
        if not rows or len(present) != len(rows):
            return None
        return mean_rows(present)

    # -- final verdict -----------------------------------------------------------

    def _final_verdict(
        self,
        target: OptimizableAgent,
        train: GoldenDataset,
        holdout: GoldenDataset | None,
        automatic: bool,
        baseline_snapshot: dict[str, Any],
        baseline_rows: list[float | None] | None,
        state: _SearchState,
    ) -> _ValidationGate:
        """Decide whether the search's winner is applied, and how sure that is.

        On entry the live ``target`` carries ``state.best_config``; on exit it
        carries it if the verdict passed and the baseline if it did not.

        With a held-out set (and the gate on) the winner needs a held-out
        **gain**. Otherwise it is judged on the training rows -- re-measured
        afresh for a non-deterministic target, since the search's own
        measurements of the winner are the lucky draws that made it win.
        """
        basis = "held_out_auto" if automatic else "held_out"
        overlap = self._overlap_note(train, holdout) if holdout is not None else ""
        if overlap:
            self._holdout_note = overlap
        if holdout is not None and (not state.best_config or (self.validation_gate and overlap)):
            return self._baseline_on_holdout(
                target, holdout, baseline_snapshot, state.best_config, basis
            )
        if not state.best_config:
            return _ValidationGate(basis="")
        if holdout is not None and self.validation_gate:
            return self._held_out_verdict(
                target, holdout, baseline_snapshot, state.best_config, basis
            )
        gate = self._training_verdict(target, train, baseline_snapshot, baseline_rows, state)
        if holdout is not None:
            # Gate off: the held-out score of what the training verdict applied is only reported.
            tuned = self._evaluate_validation(target, holdout)
            gate.score = tuned.score
            gate.complete = tuned.is_complete
        return gate

    def _baseline_on_holdout(
        self,
        target: OptimizableAgent,
        holdout: GoldenDataset,
        baseline_snapshot: dict[str, Any],
        best_config: dict[str, Any],
        basis: str,
    ) -> _ValidationGate:
        """The untuned agent's held-out score, when there is no winner the gate could verify.

        Either the search found nothing, or the gate is on and the training
        and held-out inputs overlap, which rejects the winner unchecked.
        """
        rejected = bool(best_config)
        if rejected:
            target.restore(baseline_snapshot)
        baseline = self._evaluate_validation(target, holdout)
        return _ValidationGate(
            score=baseline.score,
            complete=baseline.is_complete,
            baseline_score=baseline.score,
            rejected=rejected,
            discarded=rejected,
            rejected_config=dict(best_config),
            reason="overlapping training and held-out inputs" if rejected else "",
            basis=basis,
            mde=min_detectable_effect(baseline.n_scored, self.alpha),
        )

    def _held_out_verdict(
        self,
        target: OptimizableAgent,
        holdout: GoldenDataset,
        baseline_snapshot: dict[str, Any],
        best_config: dict[str, Any],
        basis: str,
    ) -> _ValidationGate:
        """Apply the winner only if it gains on rows the search never saw.

        Both sides are compared on the rows *both* passes scored, so a row
        throttled in one pass drops out of the other too and a partial pass is
        still a like-for-like comparison. If no row survives, there is no
        evidence of a gain and the winner is not applied.
        """
        tuned_reports, base_reports = self._paired_passes(
            target, baseline_snapshot, best_config, holdout
        )
        tuned_score = mean_score(tuned_reports)
        base_score = mean_score(base_reports)
        base_complete = all(r.is_complete for r in base_reports)
        complete = base_complete and all(r.is_complete for r in tuned_reports)
        comparison = self._compare(
            self._rows_of(base_reports),
            self._rows_of(tuned_reports),
            repeats=self._repeats(),
            interval=True,
        )
        if comparison is None:
            return _ValidationGate(
                score=base_score,
                complete=base_complete,
                baseline_score=base_score if base_complete else None,
                rejected=True,
                discarded=True,
                rejected_config=dict(best_config),
                notes=[self._missing_rows_note],
                basis=basis,
                reason="no paired held-out results",
                inconclusive=True,
            )
        mde = self._mde(comparison)
        costs = self._cost_change(self._costs(base_reports), self._costs(tuned_reports))
        refusal = self._held_out_refusal(comparison, costs, mde)
        if refusal is not None:
            # Leave the baseline applied: the agent is exactly as it was given.
            sentence, reason, inconclusive = refusal
            note = (
                f"Validation gate: the tuned configuration scored {tuned_score:.4f} on the "
                f"held-out set against {base_score:.4f} for the untuned agent "
                f"({comparison.describe()}). {sentence}"
            )
            logger.warning("[%s] %s", self.strategy_name, note)
            return _ValidationGate(
                score=base_score,
                complete=base_complete,
                baseline_score=base_score if base_complete else None,
                rejected=True,
                rejected_config=dict(best_config),
                notes=[note],
                comparison=comparison,
                basis=basis,
                discarded=True,
                reason=reason,
                inconclusive=inconclusive,
                alpha_used=self.alpha,
                mde=mde,
                costs=costs,
            )
        target.restore(baseline_snapshot)
        target.apply(best_config)
        notes = self._verdict_notes(comparison, basis)
        return _ValidationGate(
            score=tuned_score,
            complete=complete,
            baseline_score=base_score if base_complete else None,
            comparison=comparison,
            basis=basis,
            notes=notes,
            alpha_used=self.alpha,
            mde=mde,
            costs=costs,
        )

    _missing_rows_note = (
        "No configuration was applied because paired scores were unavailable. "
        "Set EvaluationHarness max_results high enough to keep every row."
    )

    def _held_out_refusal(
        self, comparison: PairedComparison, costs: _CostChange | None, mde: float | None
    ) -> _Refusal | None:
        """Why the held-out check does not let the winner be applied, if it does not."""
        if self._for_cost:
            return self._cost_refusal(comparison, costs, "on the held-out set")
        if self._passes(comparison):
            return None
        # "No gain" is evidence against it; an unconfirmed positive gain is a lack of power.
        if comparison.delta > self.min_improvement:
            power = (
                "too few rows for any outcome to be significant"
                if mde is None
                else f"only a gain of {mde:+.2f} or more could have been confirmed"
            )
            return (
                "That is a held-out gain, but not a significant one, so it was NOT applied. "
                f"This is INCONCLUSIVE, not evidence that the tuning failed: on "
                f"{comparison.n_rows} held-out row(s) {power}. Add held-out rows, or review "
                "OptimizationResult.rejected_config by hand.",
                "inconclusive on the held-out set (gain not significant)",
                True,
            )
        return (
            "A held-out gain is required, so it was NOT applied. The gain on the "
            "training data did not generalise; add rows or review "
            "OptimizationResult.rejected_config by hand.",
            "no gain on the held-out set",
            False,
        )

    def _training_refusal(
        self, comparison: PairedComparison, costs: _CostChange | None, caveats: str
    ) -> _Refusal | None:
        """Why the training rows do not let the winner be applied, if they do not."""
        if self._for_cost:
            caveats = f" ({comparison.describe()}){caveats}"
            return self._cost_refusal(comparison, costs, "on the training rows", caveats=caveats)
        if self._passes(comparison):
            return None
        return (
            f"Significance: the best configuration found is not a significant gain over "
            f"the untuned agent ({comparison.describe()}), so it was NOT applied."
            f"{caveats} Add rows, pass a val_dataset, or raise repeats for a noisy "
            "target.",
            "gain not significant",
            comparison.delta > self.min_improvement,
        )

    def _training_verdict(
        self,
        target: OptimizableAgent,
        train: GoldenDataset,
        baseline_snapshot: dict[str, Any],
        baseline_rows: list[float | None] | None,
        state: _SearchState,
    ) -> _ValidationGate:
        """Judge the winner on the training rows, when there is no held-out set.

        These are the rows the search selected the winner on. Testing the best
        of ``n`` candidates at ``alpha`` on those rows is not a 5% test: with
        fifty candidates of no effect at all it reports a significant gain
        about a third of the time. So the winner's p-value is taken from the
        distribution of the *best* candidate's gain across everything the
        search compared (:func:`selection_adjusted_p_value`), which holds the
        chance of crowning a no-effect winner at ``alpha`` without throwing
        away the power a plain division of the level would. A run for cost
        divides the level: no sign flip answers its question.

        A noisy target is measured afresh for the verdict, and adjusted all the
        same. New measurements take away the luck of the draw but not of the
        rows: a candidate that happens to suit these ones was selected for it,
        and suits them again however often it is run.
        """
        exclude = self._excluded_rows(compose(baseline_snapshot, state.best_config))
        n_comparisons = self._n_comparisons(state.history, baseline_snapshot)
        alpha_used = self.alpha
        incumbent, challenger, spent = self._training_measurements(
            target, train, baseline_snapshot, baseline_rows, state
        )
        comparison = self._compare(
            incumbent,
            challenger,
            exclude=exclude,
            repeats=self._repeats(),
            interval=True,
        )
        if comparison is None:
            target.restore(baseline_snapshot)
            return _ValidationGate(
                rejected_config=dict(state.best_config),
                discarded=True,
                notes=[self._missing_rows_note],
                basis="training",
                reason="no paired training results",
                inconclusive=True,
            )
        correction = ""
        adjusted = False
        mde_adjusted: float | None = None
        tried = n_comparisons if getattr(self, "correct_multiple_comparisons", True) else 1
        costs = self._cost_change(*spent, candidates=tried)
        if incumbent is not None and challenger is not None and tried > 1:
            comparison, alpha_used, correction = self._selection_adjusted(
                comparison, incumbent, challenger, exclude, n_comparisons
            )
            adjusted = True
            if not self._for_cost:
                mde_adjusted = self._selection_mde(
                    comparison, incumbent, challenger, exclude, n_comparisons
                )
        mde = self._mde(comparison)
        floor = ""
        if adjusted and mde is not None and mde_adjusted != mde:
            floor = (
                (
                    f" Beside {n_comparisons} candidates the smallest gain these rows could "
                    f"have confirmed is {mde_adjusted:.2f}"
                )
                if mde_adjusted is not None
                else (
                    f" Beside {n_comparisons} candidates no gain on these rows could have "
                    "been confirmed"
                )
            ) + f" (min_detectable_effect_adjusted; {mde:.2f} for a single candidate)."
        refusal = self._training_refusal(comparison, costs, f"{correction}{floor}")
        if refusal is not None:
            target.restore(baseline_snapshot)
            note, reason, inconclusive = refusal
            logger.warning("[%s] %s", self.strategy_name, note)
            return _ValidationGate(
                rejected_config=dict(state.best_config),
                notes=[note],
                comparison=comparison,
                basis="training",
                discarded=True,
                reason=reason,
                inconclusive=inconclusive,
                n_comparisons=n_comparisons,
                alpha_used=alpha_used,
                mde=mde,
                mde_adjusted=mde_adjusted,
                mde_is_adjusted=adjusted,
                costs=costs,
            )
        target.restore(baseline_snapshot)
        target.apply(state.best_config)
        notes = self._verdict_notes(comparison, "training", correction, floor)
        return _ValidationGate(
            comparison=comparison,
            basis="training",
            notes=notes,
            n_comparisons=n_comparisons,
            alpha_used=alpha_used,
            mde=mde,
            mde_adjusted=mde_adjusted,
            mde_is_adjusted=adjusted,
            costs=costs,
        )

    def _training_measurements(
        self,
        target: OptimizableAgent,
        train: GoldenDataset,
        baseline_snapshot: dict[str, Any],
        baseline_rows: list[float | None] | None,
        state: _SearchState,
    ) -> tuple[
        list[float | None] | None,
        list[float | None] | None,
        tuple[list[float | None] | None, list[float | None] | None],
    ]:
        """The untuned agent's scores and the winner's for the training verdict,
        and what the runs behind them cost: the search's own, or for a noisy
        target new ones."""
        if self._fresh_measurements():
            tuned, untuned = self._paired_passes(
                target, baseline_snapshot, state.best_config, train
            )
            spent = self._costs(untuned), self._costs(tuned)
            return self._rows_of(untuned), self._rows_of(tuned), spent
        best = state.best_rows
        if best is None:
            best = row_scores(state.best_report)
        return baseline_rows, best, (state.baseline_costs, state.best_costs)

    def _mde(self, comparison: PairedComparison) -> float | None:
        """The smallest gain ``comparison`` could have confirmed; a run for
        cost looks for none."""
        return None if self._for_cost else comparison.min_detectable_effect

    @staticmethod
    def _n_comparisons(history: Sequence[Trial], baseline_snapshot: dict[str, Any]) -> int:
        """Distinct measured candidates that differ from the untuned agent."""
        seen: set[str] = set()
        for trial in history:
            if trial.error is not None:
                continue
            if all(same(v, baseline_snapshot.get(k)) for k, v in trial.config.items()):
                continue  # the baseline itself, re-measured
            seen.add(config_key(trial.config))
        return max(1, len(seen))

    def _verdict_notes(
        self,
        comparison: PairedComparison | None,
        basis: str,
        correction: str = "",
        floor: str = "",
    ) -> list[str]:
        """What an applied-but-unproven or selection-biased verdict needs to say."""
        if comparison is None:
            return []
        notes: list[str] = []
        if not comparison.decidable:
            claim = "that its score holds" if self._for_cost else "the gain"
            notes.append(
                f"Small sample: {comparison.describe()}. The configuration was applied on "
                f"its point estimate, but {claim} is unproven (significant=False, "
                "improved=False) until it is shown on more rows."
            )
        elif basis == "training" and comparison.significant:
            split_hint = ""
            if self.holdout_fraction > 0:
                split_hint = (
                    f" (or give the golden set at least {self._rows_for_auto_holdout()} rows "
                    "for an automatic hold-out)"
                )
            notes.append(
                "Significance was measured on the training rows the search selected on, "
                f"which flatters the winner.{correction} That correction rules out a lucky "
                "pick among the candidates; it cannot rule out a candidate fitted to these "
                f"very rows (verified=False). Pass a val_dataset{split_hint} for an unbiased "
                f"check.{floor}"
            )
        return notes

    def _rows_for_auto_holdout(self) -> int:
        """The smallest golden set :meth:`_resolve_holdout` would split."""
        n = self.min_holdout_rows
        if self._for_cost and self.holdout_mde is not None:  # a tight margin takes thousands
            held_out = min_rows_for_margin(self.alpha, self.margin)
            n = max(n, int((held_out - 1) / self.holdout_fraction))
        while True:
            held = int(round(n * self.holdout_fraction))
            if (
                held >= self.min_holdout_rows
                and n - held >= self.min_holdout_rows
                and self._holdout_has_power(held)
            ):
                return n
            n += 1

    def _tunable_names(self, target: OptimizableAgent) -> list[str]:
        """Parameters this strategy could vary: those with more than one value."""
        names: list[str] = []
        for param in target.search_space.optimizable():
            try:
                options = param.enumerate_candidates()
            except Exception:
                continue
            if len(options) > 1:
                names.append(param.name)
        return names

    @staticmethod
    def _untuned(names: list[str], history: list[Trial], snapshot: dict[str, Any]) -> list[str]:
        """Which of ``names`` no trial ever moved away from its starting value."""
        return [
            name
            for name in names
            if not any(
                t.error is None
                and name in t.config
                and not same(t.config[name], snapshot.get(name))
                for t in history
            )
        ]

    def _warn_untuned(self, untuned: list[str]) -> str:
        note = (
            f"Not tuned: {', '.join(untuned)} received zero evaluations (the budget ran out, "
            "no candidate was proposed, or every candidate failed to apply) and were left as "
            "they were. Raise max_evals or narrow the search space."
        )
        logger.warning("[%s] %s", self.strategy_name, note)
        return note

    # -- strategy hook ---------------------------------------------------------

    def _search(
        self, target: OptimizableAgent, dataset: GoldenDataset, state: _SearchState
    ) -> None:
        """Populate ``state`` with trials. Overridden by concrete optimizers."""
        raise NotImplementedError

    # -- shared helpers --------------------------------------------------------

    def _eval_config(
        self,
        target: OptimizableAgent,
        config: dict[str, Any],
        dataset: GoldenDataset,
        *,
        fresh: bool = False,
    ) -> EvaluationReport:
        """Evaluate a *full* config relative to the baseline snapshot.

        Restores the baseline first so configs compose predictably regardless of
        whatever the previous trial left applied. When evaluation caching is on
        and this exact live state has already been measured against this
        dataset, the recorded report is returned without re-running the agent
        -- the restore/apply still happens, so live-state side effects (what
        proposers read off the components) are identical either way.

        ``fresh=True`` always re-runs and never stores: a repeated measurement
        of a non-deterministic target is only a measurement if it is a new
        draw, and a cached one would make every "repeat" the same sample.
        """
        apply_over(target, self._current_baseline, config)
        if fresh:
            return self._evaluate_pass(target, dataset)
        cached = self._cached_report(target, dataset)
        if cached is not None:
            return cached
        report = self._evaluate_pass(target, dataset)
        self._store_report(target, dataset, report)
        return report

    def _trial(
        self,
        target: OptimizableAgent,
        state: _SearchState,
        config: dict[str, Any],
        dataset: GoldenDataset,
    ) -> tuple[bool, float]:
        """Measure ``config`` against the incumbent, record the trial.

        Deterministic target: one (cacheable) measurement of the challenger,
        compared row by row with the incumbent's recorded rows. Otherwise both
        are re-measured ``repeats`` times, alternately, on the same rows -- a
        fresh incumbent each time, so one lucky-low incumbent measurement
        cannot make every later challenger look good.

        Returns ``(accepted, rank_score)``; the rank score is the challenger's
        mean over the rows it was compared on (its own demonstration rows
        left out), for strategies that rank a population.
        """
        exclude = self._excluded_rows(
            compose(self._current_baseline, config),
            compose(self._current_baseline, state.best_config),
        )
        try:
            reports, incumbent, challenger = self._measure_trial(target, state, config, dataset)
        except (ParameterWriteError, ConfigApplyError) as exc:
            return self._record_unwritable(target, state, config, exc), float("-inf")
        repeats = self._repeats()
        comparison = self._compare(incumbent, challenger, exclude=exclude, repeats=repeats)
        rank = mean_score(reports)
        compared: float | None = None
        if challenger is not None:
            kept = [v for i, v in enumerate(challenger) if v is not None and i not in exclude]
            if kept:
                rank = sum(kept) / len(kept)
                if exclude:
                    compared = rank
        if self._for_cost:  # the cheapest of those whose score holds
            held = comparison is not None and self._passes(comparison)
            rank = -mean_cost(self._costs(reports)) if held else float("-inf")
        accepted = self._record(
            state,
            config,
            reports[-1],
            comparison=comparison,
            rows=challenger,
            reports=reports,
            compared_score=compared,
            n_excluded_rows=len(exclude) if compared is not None else 0,
        )
        return accepted, rank

    def _measure_trial(
        self,
        target: OptimizableAgent,
        state: _SearchState,
        config: dict[str, Any],
        dataset: GoldenDataset,
    ) -> tuple[list[EvaluationReport], list[float | None] | None, list[float | None] | None]:
        """``(challenger reports, incumbent rows, challenger rows)`` for one trial.

        A candidate about to win on one measurement that does not reproduce it
        was a single lucky draw: its cached report is dropped, and this trial
        and every later one are measured with repeats. In a run for cost the
        incumbent rows are the untuned agent's, as its baseline measured them.
        """
        if not self._fresh_measurements():
            report = self._measure_once(target, state, config, dataset)
            incumbent = self._rows_to_beat(state)
            challenger = row_scores(report)
            if not self._may_reprobe() or not self._would_win(state, report):
                return [report], incumbent, challenger
            again = self._eval_config(target, config, dataset, fresh=True)
            again_rows = row_scores(again)
            assert challenger is not None
            if again_rows is None or not rows_differ(challenger, again_rows):
                return [report], incumbent, challenger
            self._switch_to_repeats(challenger, again_rows, "a candidate that was about to win")
            self._forget_report(target, dataset)
        repeats = self._repeats()
        incumbent_reports: list[EvaluationReport] = []
        reports: list[EvaluationReport] = []
        for _ in range(repeats):
            if not self._for_cost:
                incumbent_reports.append(
                    self._eval_config(target, state.best_config, dataset, fresh=True)
                )
            reports.append(self._eval_config(target, config, dataset, fresh=True))
        rows = self._rows_to_beat(state) if self._for_cost else self._rows_of(incumbent_reports)
        return reports, rows, self._rows_of(reports)

    def _measure_once(
        self,
        target: OptimizableAgent,
        state: _SearchState,
        config: dict[str, Any],
        dataset: GoldenDataset,
    ) -> EvaluationReport:
        """One measurement of ``config``, a recorded one if there is one. A run for
        cost does not let a candidate win on what it cost in an earlier run: that
        one is measured now."""
        report = self._eval_config(target, config, dataset)
        if self._cost_is_old(report) and self._would_win(state, report):
            report = self._eval_config(target, config, dataset, fresh=True)
            self._store_report(target, dataset, report)
        return report

    def _cost_is_old(self, report: EvaluationReport) -> bool:
        """Whether, in a run for cost, ``report`` was read back from the checkpoint
        of an earlier run: prices and token use may have changed since, and unlike
        the scores nothing checks them."""
        checkpoint: _Checkpoint | None = getattr(self, "_checkpoint", None)
        if checkpoint is None or not self._for_cost:
            return False
        return any(report is old for old in checkpoint.read_back)

    def _rows_to_beat(self, state: _SearchState) -> list[float | None] | None:
        """The scores a candidate is compared with: the best so far's, or in
        a run for cost the untuned agent's."""
        rows = None if self._for_cost else getattr(state, "best_rows", None)
        return rows if rows is not None else self._scores_to_beat(state.best_report)

    def _scores_to_beat(self, best: EvaluationReport | None) -> list[float | None] | None:
        return self._untuned_rows if self._for_cost else row_scores(best)

    def _cheaper(self, state: _SearchState, costs: list[float | None] | None) -> bool:
        """Whether runs that cost ``costs`` are cheaper than the best so
        far's, on the same rows; ``True`` in a run for score, where it does
        not matter."""
        if not self._for_cost:
            return True
        pair = cost_pair(state.best_costs, costs)
        return pair is not None and pair[1] < pair[0]  # false if either is NaN: not known

    def _would_win(self, state: _SearchState, report: EvaluationReport) -> bool:
        """Whether this one measurement would make its candidate the best so far."""
        challenger = row_scores(report)
        if challenger is None or not report.is_complete:
            return False
        comparison = self._compare(self._rows_to_beat(state), challenger)
        wins = comparison is not None and self._passes(comparison)
        return wins and self._cheaper(state, self._costs([report]))

    def _record_unwritable(
        self,
        target: OptimizableAgent,
        state: _SearchState,
        config: dict[str, Any],
        exc: Exception,
    ) -> bool:
        """Record a candidate that could not be written, and put the incumbent back.

        A failed write is a failed *candidate*. It is never evaluated: the
        agent does not hold that configuration, so any score would belong to
        something else. The parameter stays in the search -- a setter that
        refuses ``temperature=3.0`` says nothing about ``0.5``.
        """
        logger.warning(
            "[%s] candidate %r could not be applied and was not evaluated: %s",
            self.strategy_name,
            jsonable(config),
            exc,
        )
        trial = Trial(
            config=dict(config),
            score=0.0,
            strategy=self.strategy_name,
            accepted=False,
            complete=False,
            error=f"{type(exc).__name__}: {exc}",
        )
        state.history.append(trial)
        # Back to the incumbent; if even that cannot be written the run cannot go on, so it raises.
        apply_over(target, self._current_baseline, state.best_config)
        self._announce(trial)
        return False

    def _announce(self, trial: Trial) -> None:
        """Persist a trial and tell the caller's ``on_trial`` about it."""
        checkpoint = getattr(self, "_checkpoint", None)
        if checkpoint is not None:
            checkpoint.write_trial(trial)
        callback = getattr(self, "on_trial", None)
        if callback is not None:
            try:
                callback(trial)
            except Exception:  # a progress display must not cost the run
                logger.warning(
                    "[%s] on_trial callback raised; continuing", self.strategy_name, exc_info=True
                )

    # -- evaluation cache ------------------------------------------------------

    def _cache_key(self, target: OptimizableAgent, dataset: GoldenDataset) -> str | None:
        """Key the harness and the *live* parameter state against a dataset.

        The key renders every parameter's current value with ``repr``: equal
        primitives (prompts, models, temperatures) collide -- a hit -- while
        live objects (tool lists holding callables) render by identity, so two
        distinct-but-equal objects miss rather than falsely hit, which only
        costs a re-run. Keyed on the live snapshot rather than the candidate
        diff so a stage baseline and the previous stage's winning trial -- the
        same state reached through different configs -- share a key.

        The harness is part of the key because a report is only reusable by an
        evaluator that would have produced it: a pipeline may be assembled
        from stages carrying *different* harnesses (other metrics, another
        judge), and without the harness in the key such a stage would rank its
        candidates against scores measured by a different evaluator. Stages
        sharing one harness instance -- how :func:`make_default_optimizer`
        builds pipelines -- still share hits. Returns ``None`` (no caching)
        when the state cannot be rendered.

        The dataset is keyed by identity, so it is kept alive for as long as
        the cache is: a freed subset's id is handed to the next one built
        (fold parts, halving rungs), and its reports would then answer for
        rows they were never measured on.
        """
        try:
            state = target.snapshot()
            rendered = ",".join(f"{name}={state[name]!r}" for name in sorted(state))
        except Exception:
            return None
        pins = getattr(self, "_cache_pins", None)
        if pins is None:
            pins = self._cache_pins = {}
        pins[id(dataset)] = dataset
        return f"{id(self.harness)}|{id(dataset)}|{rendered}"

    def _cached_report(
        self, target: OptimizableAgent, dataset: GoldenDataset
    ) -> EvaluationReport | None:
        """Return the recorded report for the current live state, if any.

        Attribute access is defensive (``getattr`` with a disabled default)
        because ``_evaluate_baseline`` is a documented extension point also
        exercised on minimal subclasses that skip ``Optimizer.__init__``.
        """
        cache: dict[str, EvaluationReport] | None = getattr(self, "_eval_cache", None)
        if cache is None or not getattr(self, "cache_evaluations", False):
            return None
        key = self._cache_key(target, dataset)
        if key is None:
            return None
        report = cache.get(key)
        if report is None:
            report = self._resume_report(target, dataset, cache, key)
        if report is not None and self.verbose:
            logger.info("[%s] evaluation cache hit", self.strategy_name)
        return report

    def _resume_report(
        self,
        target: OptimizableAgent,
        dataset: GoldenDataset,
        cache: dict[str, EvaluationReport],
        key: str,
    ) -> EvaluationReport | None:
        """The checkpoint's report for this state and rows, from an interrupted earlier run.

        Trust, but check once: the file's fingerprint cannot see a change to
        the agent's own code. The first evaluation this run would read back is
        measured afresh instead and compared with the stored one in
        :meth:`_store_report`.
        """
        checkpoint: _Checkpoint | None = getattr(self, "_checkpoint", None)
        if checkpoint is None:
            return None
        persistent = self._persistent_key(target, dataset)
        report = checkpoint.lookup(persistent)
        if report is None:
            return None
        if not checkpoint.verified:
            checkpoint.pending = (persistent, report)
            return None
        cache[key] = report
        checkpoint.read_back.append(report)
        logger.info("[%s] resumed one evaluation from %s", self.strategy_name, checkpoint.path)
        return report

    def _persistent_key(self, target: OptimizableAgent, dataset: GoldenDataset) -> str | None:
        """A key that means the same thing in another process.

        Metric names and primary, the dataset's rows, and the live parameter
        values -- but only when every value is plain data. A state holding a
        live object renders by identity, which no later run can match, so it
        has no persistent key and is simply re-measured.
        """
        try:
            state = target.snapshot()
            if not all(is_plain_data(v) for v in state.values()):
                return None
            rendered = json.dumps(
                {name: jsonable(state[name]) for name in sorted(state)}, sort_keys=True
            )
            metrics = ",".join(m.name for m in getattr(self.harness, "metrics", []))
            primary = getattr(self.harness, "primary_metric", "")
            return hashlib.sha256(
                f"{metrics}|{primary}|{dataset.fingerprint()}|{rendered}".encode()
            ).hexdigest()
        except Exception:
            return None

    def _forget_report(self, target: OptimizableAgent, dataset: GoldenDataset) -> None:
        """Drop the cached report for the current live state, if there is one."""
        cache: dict[str, EvaluationReport] | None = getattr(self, "_eval_cache", None)
        key = self._cache_key(target, dataset)
        if cache is not None and key is not None:
            cache.pop(key, None)

    def _store_report(
        self, target: OptimizableAgent, dataset: GoldenDataset, report: EvaluationReport
    ) -> None:
        """Record a report for the current live state.

        Incomplete reports (rows lost to transient provider failures) are never
        stored: their scores are means over a subset, and freezing one would
        also defeat the baseline's deliberate re-run-on-incomplete machinery.
        """
        cache: dict[str, EvaluationReport] | None = getattr(self, "_eval_cache", None)
        if cache is None or not getattr(self, "cache_evaluations", False):
            return
        if not report.is_complete:
            return
        key = self._cache_key(target, dataset)
        if key is not None:
            cache[key] = report
        checkpoint = getattr(self, "_checkpoint", None)
        if checkpoint is not None and not self._fresh_measurements():
            persistent = self._persistent_key(target, dataset)
            checkpoint.verify(persistent, report)
            checkpoint.write_evaluation(persistent, report)

    def _evaluate_baseline(
        self, target: OptimizableAgent, dataset: GoldenDataset
    ) -> EvaluationReport:
        """Evaluate the starting configuration, re-running an incomplete result.

        The baseline never passes through :meth:`_record`, so the completeness
        invariant enforced there does not reach it -- and the baseline is the
        one score every candidate is measured against. A baseline throttled on a
        hard row scores over its survivors, sets ``best_score`` too high, and no
        fully-evaluated candidate can beat it: the search then returns the
        starting config as the winner, which looks like "nothing improved on
        your prompt" rather than like a broken run.

        A baseline is re-run once rather than rejected outright, because there is
        nothing to fall back to. If it is *still* incomplete this raises: a
        logged warning is too easy to lose in a long run's output, and the
        failure mode it precedes is a wrong answer wearing the costume of a
        valid one.

        With evaluation caching on, a baseline whose exact state was already
        measured in this run reuses that report -- which is how a pipeline
        stage's baseline (the previous stage's winner) stops costing a
        full-dataset pass. Only complete reports are ever cached, so the
        re-run-on-incomplete path below always operates on fresh evaluations.
        """
        # Only the run's first baseline is the untuned agent; a stage's or a fold's was measured.
        first = getattr(self, "_baseline_stats", None) is None
        cached = self._cached_report(target, dataset)
        if cached is not None and not self._cost_is_old(cached):
            if first:
                self._note_baseline(cached)
            return cached
        report = self._evaluate_pass(target, dataset)
        if first:
            self._note_baseline(report)
        if report.is_complete:
            self._store_report(target, dataset, report)
            return report
        logger.warning(
            "[%s] baseline scored %.4f over %d of %d rows (%d transient failures); re-running",
            self.strategy_name,
            report.score,
            report.n_scored,
            report.n_evaluated,
            report.n_transient_errors,
        )
        retried = self._evaluate_pass(target, dataset)
        if first:
            self._note_baseline(retried)
        if not retried.is_complete:
            raise IncompleteEvaluationError(
                f"{self.strategy_name}: the baseline evaluation still could not score "
                f"{retried.n_transient_errors} of {retried.n_evaluated} rows after a re-run "
                f"(transient provider failures). Every candidate is compared against the "
                f"baseline, so continuing would silently return the starting configuration "
                f"as the winner. Lower the concurrency, widen the retry policy, or wait for "
                f"the provider to recover."
            )
        self._store_report(target, dataset, retried)
        return retried

    @property
    def _rewriting_judge(self) -> Any:
        """The judge that critiques and rewrites: ``proposer_judge``, else ``judge``."""
        return self.proposer_judge if self.proposer_judge is not None else self.judge

    def _shared_judge_notes(self) -> list[str]:
        """Say so when the judge that writes candidates also marks them.

        "Same judge" means the same object *or* the same underlying completion
        callable: two ``LLMJudge`` instances over one model are one marker with
        two rubrics, not an independent second opinion.
        """
        rewriting = self._rewriting_judge
        if rewriting is None:
            return []
        scoring = [
            j
            for j in (getattr(m, "judge", None) for m in getattr(self.harness, "metrics", []))
            if j is not None
        ]

        def same(a: Any, b: Any) -> bool:
            if a is b:
                return True
            ca, cb = getattr(a, "complete", None), getattr(b, "complete", None)
            return ca is not None and ca is cb

        if not any(same(rewriting, j) for j in scoring):
            return []
        note = (
            "Independence: the judge that rewrites prompts is also the judge that scores "
            "them, so reported gains may partly reflect the judge preferring its own "
            "writing. The held-out validation gate does not correct for this (the same "
            "judge scores it). Pass proposer_judge=<a judge on a different model family>, "
            "or score with a deterministic metric."
        )
        if not self._shared_judge_warned:
            self._shared_judge_warned = True
            logger.warning("[%s] %s", self.strategy_name, note)
        return [note]

    def _evaluate_validation(
        self, target: OptimizableAgent, dataset: GoldenDataset
    ) -> EvaluationReport:
        """Evaluate the held-out set, re-running once if throttling cost it rows.

        Validation does not steer the search, so unlike the baseline this never
        aborts -- a partial held-out score is still worth reporting. It must not
        be reported *as if* it were whole, though: it is the number a user reads
        to decide whether the tuned config generalises, and a mean over the rows
        that happened to survive throttling silently answers a different
        question. The completeness travels with it on
        :attr:`OptimizationResult.validation_complete`.
        """
        report = self._evaluate_pass(target, dataset)
        if report.is_complete:
            return report
        logger.warning(
            "[%s] validation scored %.4f over %d of %d rows (%d transient failures); re-running",
            self.strategy_name,
            report.score,
            report.n_scored,
            report.n_evaluated,
            report.n_transient_errors,
        )
        retried = self._evaluate_pass(target, dataset)
        if not retried.is_complete:
            logger.error(
                "[%s] validation is still incomplete after a re-run (%d of %d rows lost to "
                "transient failures). validation_score covers only the rows that succeeded; "
                "OptimizationResult.validation_complete is False.",
                self.strategy_name,
                retried.n_transient_errors,
                retried.n_evaluated,
            )
        return retried

    def _trial_gain(
        self, state: _SearchState, comparison: PairedComparison | None, score: float
    ) -> bool:
        if comparison is not None:
            return self._passes(comparison)
        if state.best_report is None and not self._for_cost:
            return score > state.best_score + self.min_improvement
        if self._missing_rows_note not in self._recommendations:
            self._recommendations.append(self._missing_rows_note)
        return False

    def _record(
        self,
        state: _SearchState,
        config: dict[str, Any],
        report: EvaluationReport,
        *,
        comparison: PairedComparison | None = None,
        rows: list[float | None] | None = None,
        reports: Sequence[EvaluationReport] | None = None,
        compared_score: float | None = None,
        n_excluded_rows: int = 0,
    ) -> bool:
        """Record a trial and update the best-so-far. Returns True if accepted.

        Acceptance is a statistical decision on the per-row deltas between the
        challenger and the incumbent (:meth:`_passes`), never a comparison of
        two means. If either side lacks per-row results, no gain can be established.

        An *incomplete* trial can never be accepted, however well it scored.
        Transient failures drop rows from the score, so an incomplete trial's
        mean is taken over a different subset than its rivals' -- a candidate
        that answers one easy row and gets throttled on a hard one scores 1.0
        and would otherwise beat a fully-evaluated 0.9. Excluding throttled rows
        stops throttling from *penalising* a candidate; refusing to crown a
        partial trial stops it from *rewarding* one. Both are needed, or the
        search still selects for luck, just in the opposite direction.
        """
        measured = list(reports) if reports else [report]
        complete = all(r.is_complete for r in measured)
        score = mean_score(measured)
        if reports is None:
            rows = row_scores(report)
            comparison = self._compare(self._scores_to_beat(state.best_report), rows)
        costs = self._costs(measured)
        gain = self._trial_gain(state, comparison, score) and self._cheaper(state, costs)
        violations = self._constraint_violations(measured) if complete and gain else []
        accepted = complete and gain and not violations
        trial = Trial(
            config=dict(config),
            score=score,
            strategy=self.strategy_name,
            accepted=accepted,
            metrics=mean_aggregate(measured),
            complete=complete,
            n_transient_errors=sum(r.n_transient_errors for r in measured),
            delta=getattr(comparison, "delta", None),
            p_value=getattr(comparison, "p_value", None),
            significant=getattr(comparison, "significant", None),
            n_rows=getattr(comparison, "n_rows", 0),
            repeats=len(measured),
            constraint_violations=violations,
            compared_score=compared_score,
            n_excluded_rows=n_excluded_rows,
            cost_usd=known_cost(costs),
        )
        if violations:
            logger.info(
                "[%s] trial #%d scored %.4f (a gain) but was not accepted: %s",
                self.strategy_name,
                len(state.history) + 1,
                score,
                "; ".join(violations),
            )
        if not complete:
            logger.warning(
                "[%s] trial #%d scored %.4f over %d of %d rows (%d transient failures); "
                "not eligible to win -- its score is not comparable with a complete trial's",
                self.strategy_name,
                len(state.history) + 1,
                report.score,
                report.n_scored,
                report.n_evaluated,
                report.n_transient_errors,
            )
        state.history.append(trial)
        self._note_candidate(rows, complete)
        if accepted:
            state.best_config = dict(config)
            state.best_score = score
            state.best_report = report
            state.best_rows = rows
            state.best_costs = costs
        self._announce(trial)
        if self.verbose:
            # Budget position and elapsed time tell a run still working from one that hung.
            logger.info(
                "[%s] trial %d/%d score=%.4f %s (%.1fs elapsed)",
                self.strategy_name,
                len(state.history),
                self.max_evals,
                score,
                "ACCEPT" if accepted else "",
                time.perf_counter() - self._run_started_at,
            )
        return accepted

    @property
    def _current_baseline(self) -> dict[str, Any]:
        return self._baseline_snapshot

    def _proposal_context(
        self,
        target: OptimizableAgent,
        param: Parameter,
        dataset: GoldenDataset,
        report: EvaluationReport | None,
        n: int,
    ) -> ProposalContext:
        return ProposalContext(
            parameter=param,
            agent=target,
            dataset=dataset,
            report=report,
            judge=self._rewriting_judge,
            rng=self._rng,
            n=n,
            recommendations=self._recommendations,
            judge_meter=self._meter_judge,
        )

    def _meter_judge(self, judge: Any, *, enforce: bool = True) -> Any:
        """``judge`` wrapped so its model calls are budgeted and counted.

        Proposers call their judge once or twice per parameter per round --
        to critique failures, to rewrite a prompt. Those calls cost tokens
        like any other, so they are checked against the run budgets before
        they are made and their usage lands in the run's ``usage`` as
        ``proposer_*``. With ``enforce=False`` the call is counted but never
        refused (the advisory tool suggestions after the search).
        """
        budget = getattr(self, "_budget", None)
        if judge is None or budget is None or isinstance(judge, _MeteredJudge):
            return judge
        return _MeteredJudge(judge, budget, enforce=enforce)

    # -- tool/skill suggestion -------------------------------------------------

    def _suggest_tools(self, target: OptimizableAgent, state: _SearchState) -> list[str]:
        """Ask the judge to propose new tools/skills for TOOL/SKILL components.

        Advisory only: the returned strings describe tools/skills the judge thinks
        would help, drawn from the best configuration's remaining failures. Nothing
        here is applied to the live agent -- the optimizer only *selects* among
        existing tools (via ablation proposers).
        """
        if not self.judge or not self.suggest_tools:
            return []
        if not callable(getattr(self.judge, "suggest_tools", None)):
            return []
        budget = getattr(self, "_budget", None)
        if budget is not None and budget.reason and not budget.reason.startswith("max_agent_calls"):
            # Advisory and it spends judge tokens, so not worth it past a time, token or cost limit.
            return [
                "Tool suggestions were skipped: the run had already reached "
                f"{budget.reason.split(' (')[0]}."
            ]
        # Counted towards the run's usage like any other judge call.
        suggest = self._meter_judge(self.judge, enforce=False).suggest_tools
        params = [
            p
            for p in target.search_space.optimizable()
            if p.kind in (ParameterKind.TOOL, ParameterKind.SKILL)
        ]
        if not params:
            return []
        failures = self._failure_records(state)
        out: list[str] = []
        for param in params:
            out.extend(self._tool_suggestions(param, suggest, failures))
        return out

    def _tool_suggestions(
        self, param: Parameter, suggest: Callable[..., Any], failures: list[dict[str, Any]]
    ) -> list[str]:
        """The judge's suggestions for one TOOL/SKILL parameter (none if the judge fails)."""
        component = param.component or param.name
        current = param.read()
        current_tools = list(current) if isinstance(current, (list, tuple)) else []
        try:
            items = suggest(component, failures, current_tools)
        except Exception as exc:  # a flaky judge must not abort the run
            logger.warning("suggest_tools failed for %s: %s", component, exc)
            return []
        return [self._format_tool_suggestion(component, item) for item in items or []]

    @staticmethod
    def _failure_records(state: _SearchState) -> list[dict[str, Any]]:
        """Convert the best report's failing ExampleResults into judge-ready dicts."""
        report = state.best_report
        if report is None:
            return []
        return [failure_record(r) for r in report.failures()]

    @staticmethod
    def _format_tool_suggestion(component: str, item: Any) -> str:
        """Render a judge tool suggestion as a single human-readable line."""
        if isinstance(item, dict):
            name = item.get("name", "<unnamed>")
            description = item.get("description", "")
            rationale = item.get("rationale", "")
            parts = [f"[{component}] tool '{name}'"]
            if description:
                parts.append(str(description))
            if rationale:
                parts.append(f"(why: {rationale})")
            return ": ".join(parts[:2]) + (f" {parts[2]}" if len(parts) > 2 else "")
        return f"[{component}] {item}"


@dataclass
class _SearchState:
    best_config: dict[str, Any]
    best_score: float
    best_report: EvaluationReport | None
    baseline_snapshot: dict[str, Any]
    history: list[Trial]
    #: Per-row scores of the best (averaged over repeats); ``None``: taken from ``best_report``.
    best_rows: list[float | None] | None = None
    #: With ``objective="cost"``: what each row's run cost, untuned and at the best (see row_costs).
    baseline_costs: list[float | None] | None = None
    best_costs: list[float | None] | None = None


# A tiny helper so strategies can set the baseline snapshot on the optimizer.
def bind_baseline(opt: Optimizer, snapshot: dict[str, Any]) -> None:
    opt._baseline_snapshot = snapshot


class GridSearchOptimizer(Optimizer):
    """Evaluate the Cartesian product of discrete candidate sets.

    When the full product fits the budget (``min(max_configs, max_evals)``) it
    is searched exhaustively. When it does not, truncating the product would
    try only the first few values of the first knob and never move the others
    -- so the search falls back to sweeping each knob in turn, holding the
    rest at the best found so far, with the budget shared fairly between
    knobs. Any knob that still received no evaluation is named in a warning
    and on :attr:`OptimizationResult.untuned_parameters`.
    """

    strategy_name = "grid"

    def __init__(
        self,
        harness: EvaluationHarness,
        *,
        numeric_points: int = 5,
        max_configs: int = 64,
        **kw: Any,
    ):
        super().__init__(harness, **kw)
        check_budget("numeric_points", numeric_points)
        check_budget("max_configs", max_configs)
        self.numeric_points = numeric_points
        self.max_configs = max_configs

    def _knobs(self, target: OptimizableAgent) -> list[tuple[str, list[Any]]]:
        knobs: list[tuple[str, list[Any]]] = []
        for param in target.search_space.optimizable():
            options = param.enumerate_candidates(numeric_points=self.numeric_points)
            if len(options) > 1:
                knobs.append((param.name, options))
        return knobs

    def _tunable_names(self, target: OptimizableAgent) -> list[str]:
        return [name for name, _ in self._knobs(target)]

    def _search(
        self, target: OptimizableAgent, dataset: GoldenDataset, state: _SearchState
    ) -> None:
        bind_baseline(self, state.baseline_snapshot)
        knobs = self._knobs(target)
        if not knobs:
            return
        size = 1
        for _, options in knobs:
            size *= len(options)
        if size <= min(self.max_configs, self.max_evals):
            configs = target.search_space.grid(
                numeric_points=self.numeric_points, max_configs=self.max_configs
            )
            self._prefetch(target, state, [c for c in configs if c], dataset)
            for config in configs:
                if self._out_of_budget(state):
                    return
                if not config:
                    continue
                self._trial(target, state, config, dataset)
            return
        logger.info(
            "[%s] the full grid has %d configurations but the budget allows %d; sweeping "
            "each of the %d knobs in turn instead, so none is skipped",
            self.strategy_name,
            size,
            min(self.max_configs, self.max_evals),
            len(knobs),
        )
        self._sweep(target, dataset, state, knobs)

    def _sweep(
        self,
        target: OptimizableAgent,
        dataset: GoldenDataset,
        state: _SearchState,
        knobs: list[tuple[str, list[Any]]],
    ) -> None:
        """Coordinate sweep over ``knobs`` within the budget.

        The first pass gives every knob a fair share of what is left (values
        spread evenly across its range when the share is smaller than its
        candidate list); later passes spend any remainder on untried values.
        """
        pending = {
            name: [o for o in options if not same(o, state.baseline_snapshot.get(name))]
            for name, options in knobs
        }
        order = [name for name, _ in knobs]
        first_pass = True
        while any(pending.values()):
            for position, name in enumerate(order):
                untried = pending[name]
                remaining = self.max_evals - len(state.history)
                if remaining <= 0 or self._out_of_budget(state):
                    return
                if not untried:
                    continue
                chosen = self._picks(pending, order, position, remaining, first_pass=first_pass)
                if not self._sweep_knob(target, dataset, state, name, [untried[i] for i in chosen]):
                    return
                picked = set(chosen)
                pending[name] = [v for i, v in enumerate(untried) if i not in picked]
            first_pass = False

    @staticmethod
    def _picks(
        pending: dict[str, list[Any]],
        order: list[str],
        position: int,
        remaining: int,
        *,
        first_pass: bool,
    ) -> list[int]:
        """Which untried values of ``order[position]`` to try now, by index.

        The first pass gives every knob still pending a fair share of
        ``remaining``, spread evenly across its values; later passes take all.
        """
        untried = pending[order[position]]
        if not first_pass:
            return list(range(len(untried)))
        knobs_left = sum(1 for n in order[position:] if pending[n])
        return spread(len(untried), max(1, remaining // knobs_left))

    def _sweep_knob(
        self,
        target: OptimizableAgent,
        dataset: GoldenDataset,
        state: _SearchState,
        name: str,
        values: list[Any],
    ) -> bool:
        """Try each of ``values`` for ``name`` on the best so far; ``False`` once out of budget."""
        self._prefetch(
            target, state, [{**state.best_config, name: value} for value in values], dataset
        )
        for value in values:
            if self._out_of_budget(state):
                return False
            config = dict(state.best_config)
            config[name] = value
            self._trial(target, state, config, dataset)
        return True


class RandomSearchOptimizer(Optimizer):
    """Sample random whole-space configurations and keep the best."""

    strategy_name = "random"

    def _tunable_names(self, target: OptimizableAgent) -> list[str]:
        return [
            p.name
            for p in target.search_space.optimizable()
            if (p.candidates and len(p.candidates) > 1) or p.bounds is not None
        ]

    def _search(
        self, target: OptimizableAgent, dataset: GoldenDataset, state: _SearchState
    ) -> None:
        """Try seeded random configurations, each distinct one once.

        Every draw comes from the seeded RNG and none depends on a score, so
        they are all made up front: the sequence is the one a draw-then-
        evaluate loop produces, and with ``agent_factory`` the distinct ones
        can be measured side by side before being read back in order.
        """
        bind_baseline(self, state.baseline_snapshot)
        if not target.search_space.optimizable():
            return
        seen: set[str] = set()
        draws: list[dict[str, Any]] = []
        for _ in range(self.max_evals):
            config = target.search_space.sample_config(self._rng)
            key = repr(sorted(config.items()))
            if key in seen:
                continue
            seen.add(key)
            draws.append(config)
        self._prefetch(target, state, draws, dataset)
        for config in draws:
            if self._out_of_budget(state):
                return
            self._trial(target, state, config, dataset)


class CoordinateAscentOptimizer(Optimizer):
    """Greedy per-parameter improvement driven by proposers.

    For each optimizable parameter, ask the supporting proposers for candidate
    values, evaluate each (holding the current best for all other parameters),
    and keep any significant improvement. Repeat for ``rounds`` passes or until
    a pass yields no improvement. This is the flagship strategy for prompt and
    few-shot optimization and is where the LLM judge improves instructions.

    A few-shot block is scored only on rows it was not built from: its
    demonstrations are copies of dataset rows, and a block scored on the rows
    it copied measures the copy.

    Args:
        proposers: Candidate generators. Defaults to
            :func:`~adapt_agent.optimization.proposers.default_proposers` (which
            includes the LLM proposer when a ``judge`` is supplied).
        rounds: Maximum number of full passes over the parameters.
        candidates_per_param: Proposal count hint per parameter per round.
        kinds: Restrict optimization to these parameter kinds (default: all).
    """

    strategy_name = "coordinate_ascent"

    def __init__(
        self,
        harness: EvaluationHarness,
        *,
        proposers: list[Proposer] | None = None,
        rounds: int = 2,
        candidates_per_param: int = 4,
        kinds: tuple[ParameterKind, ...] | None = None,
        **kw: Any,
    ):
        super().__init__(harness, **kw)
        self.proposers = (
            proposers if proposers is not None else default_proposers(self._rewriting_judge)
        )
        self.rounds = rounds
        self.candidates_per_param = candidates_per_param
        self.kinds = kinds

    def _params(self, target: OptimizableAgent) -> list[Parameter]:
        return [
            p
            for p in target.search_space.optimizable()
            if self.kinds is None or p.kind in self.kinds
        ]

    def _tunable_names(self, target: OptimizableAgent) -> list[str]:
        return [p.name for p in self._params(target) if proposers_for(p, self.proposers)]

    def _parameter_order(
        self,
        params: list[Parameter],
        target: OptimizableAgent,
        dataset: GoldenDataset,
        state: _SearchState,
    ) -> Iterable[Parameter]:
        return params

    def _coordinate_proposals(
        self,
        target: OptimizableAgent,
        param: Parameter,
        dataset: GoldenDataset,
        state: _SearchState,
    ) -> list[Any]:
        supporting = proposers_for(param, self.proposers)
        if not supporting:
            return []
        # The current best report lets failure-driven proposers see live errors.
        ctx = self._proposal_context(
            target, param, dataset, state.best_report, self.candidates_per_param
        )
        candidates: list[Any] = []
        for proposer in supporting:
            # A proposer may call a model: checked like a trial is.
            if self._out_of_budget(state):
                return []
            try:
                candidates.extend(proposer.propose(ctx))
            except _BudgetStop:
                raise  # a budget ran out inside the proposer: the search is over
            except Exception as exc:  # a flaky proposer must not abort the run
                logger.warning("Proposer %s failed for %s: %s", proposer.name, param.name, exc)
        self._register_demo_rows(param, ctx)
        return dedup(candidates)

    def _coordinate_trials(
        self,
        target: OptimizableAgent,
        param: Parameter,
        dataset: GoldenDataset,
        state: _SearchState,
    ) -> bool | None:
        """Return whether this parameter improved the score, or None on budget exhaustion."""
        if self._out_of_budget(state):
            return None
        candidates = self._coordinate_proposals(target, param, dataset, state)
        if not candidates:
            return False
        self._prefetch(
            target,
            state,
            [{**state.best_config, param.name: value} for value in candidates],
            dataset,
        )
        improved = False
        for value in candidates:
            if self._out_of_budget(state):
                return None
            config = {**state.best_config, param.name: value}
            accepted, _ = self._trial(target, state, config, dataset)
            improved = improved or accepted
        return improved

    def _search(
        self, target: OptimizableAgent, dataset: GoldenDataset, state: _SearchState
    ) -> None:
        bind_baseline(self, state.baseline_snapshot)
        params = self._params(target)
        if not params:
            return

        for round_idx in range(self.rounds):
            improved_this_round = False
            for param in self._parameter_order(params, target, dataset, state):
                improved = self._coordinate_trials(target, param, dataset, state)
                if improved is None:
                    return
                improved_this_round = improved_this_round or improved
            if not improved_this_round:
                if self.verbose:
                    logger.info("[%s] converged after round %d", self.strategy_name, round_idx + 1)
                break


class BootstrapFewShotOptimizer(CoordinateAscentOptimizer):
    """Coordinate ascent restricted to few-shot parameters (DSPy-style bootstrap).

    Each proposed block is scored on the rows it did not copy its
    demonstrations from, so a block can only win by helping on unseen rows.
    """

    strategy_name = "bootstrap_few_shot"

    def __init__(self, harness: EvaluationHarness, **kw: Any):
        kw.setdefault("kinds", (ParameterKind.FEW_SHOT,))
        super().__init__(harness, **kw)


class EvolutionaryOptimizer(Optimizer):
    """Population-based search: mutate configs with proposers, select the best.

    Survivors carry their measured score into the next generation instead of
    being re-evaluated, and a configuration already evaluated in this run is
    never evaluated again, so the whole budget goes on new candidates.

    Args:
        proposers: Mutation operators (default proposer set).
        population: Number of configs carried between generations.
        generations: Number of evolve/select cycles.
        mutations_per_parent: Mutations attempted per surviving parent.
    """

    strategy_name = "evolutionary"

    def __init__(
        self,
        harness: EvaluationHarness,
        *,
        proposers: list[Proposer] | None = None,
        population: int = 4,
        generations: int = 3,
        mutations_per_parent: int = 2,
        **kw: Any,
    ):
        super().__init__(harness, **kw)
        self.proposers = (
            proposers if proposers is not None else default_proposers(self._rewriting_judge)
        )
        self.population = population
        self.generations = generations
        self.mutations_per_parent = mutations_per_parent

    def _tunable_names(self, target: OptimizableAgent) -> list[str]:
        return [
            p.name
            for p in target.search_space.optimizable()
            if proposers_for(p, self.proposers) or p.candidates or p.bounds is not None
        ]

    def _search(
        self, target: OptimizableAgent, dataset: GoldenDataset, state: _SearchState
    ) -> None:
        bind_baseline(self, state.baseline_snapshot)
        params = target.search_space.optimizable()
        if not params:
            return
        # The baseline joins with the score it has: re-measuring it would learn nothing.
        seen: set[str] = {config_key({})}
        population: list[dict[str, Any]] = []
        for _ in range(self.population - 1):
            population.append(target.search_space.sample_config(self._rng))
        rank = -mean_cost(state.best_costs) if self._for_cost else state.best_score
        scored = self._next_generation(target, dataset, state, [({}, rank)], population, seen)
        for _ in range(self.generations):
            if self._out_of_budget(state):
                break
            survivors = scored[: max(1, self.population // 2)]
            offspring = self._breed(target, dataset, state, survivors)
            if not offspring:
                break
            scored = self._next_generation(target, dataset, state, survivors, offspring, seen)

    def _breed(
        self,
        target: OptimizableAgent,
        dataset: GoldenDataset,
        state: _SearchState,
        survivors: list[tuple[dict[str, Any], float]],
    ) -> list[dict[str, Any]]:
        """Mutated children of each survivor, while the budget lasts."""
        offspring: list[dict[str, Any]] = []
        for parent, _ in survivors:
            for _ in range(self.mutations_per_parent):
                if self._out_of_budget(state):  # a mutation may call a model
                    break
                child = self._mutate(target, dataset, state, parent)
                if child is not None:
                    offspring.append(child)
        return offspring

    def _next_generation(
        self,
        target: OptimizableAgent,
        dataset: GoldenDataset,
        state: _SearchState,
        kept: list[tuple[dict[str, Any], float]],
        newcomers: list[dict[str, Any]],
        seen: set[str],
    ) -> list[tuple[dict[str, Any], float]]:
        """``kept`` with the scores they have, plus the measured ``newcomers``, best first.

        Only configurations not yet measured in this run spend budget.
        """
        scored = list(kept)
        scored.extend(self._score_population(target, dataset, state, newcomers, seen=seen))
        scored.sort(key=lambda cs: cs[1], reverse=True)
        return scored

    def _mutate(
        self,
        target: OptimizableAgent,
        dataset: GoldenDataset,
        state: _SearchState,
        parent: dict[str, Any],
    ) -> dict[str, Any] | None:
        params = target.search_space.optimizable()
        param = self._rng.choice(params)
        supporting = proposers_for(param, self.proposers)
        if not supporting:
            return None
        proposer = self._rng.choice(supporting)
        ctx = self._proposal_context(target, param, dataset, state.best_report, 2)
        try:
            candidates = proposer.propose(ctx)
        except _BudgetStop:
            raise  # a budget ran out inside the proposer: the search is over
        except Exception:
            return None
        self._register_demo_rows(param, ctx)
        if not candidates:
            return None
        child = dict(parent)
        child[param.name] = self._rng.choice(candidates)
        return child

    def _score_population(
        self,
        target: OptimizableAgent,
        dataset: GoldenDataset,
        state: _SearchState,
        population: list[dict[str, Any]],
        *,
        seen: set[str] | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        """Evaluate the not-yet-seen members of ``population``, best first.

        ``seen`` is shared across generations by :meth:`_search`, so a child
        identical to an earlier configuration is skipped rather than paid for.
        An incomplete trial is left out: ``_record`` only guards the global
        best, and survivors and parents are chosen from *this* list, so an
        incomplete candidate in it would breed from a score measured over an
        easier subset -- throttling would steer the search even while being
        barred from winning it.
        """
        scored: list[tuple[dict[str, Any], float]] = []
        seen = set() if seen is None else seen
        # Members of a generation are independent, so they can be measured side by side first.
        self._prefetch(target, state, [c for c in population if config_key(c) not in seen], dataset)
        for config in population:
            if self._out_of_budget(state):
                break
            key = config_key(config)
            if key in seen:
                continue
            seen.add(key)
            _, rank = self._trial(target, state, config, dataset)
            if not state.history[-1].complete:
                continue
            scored.append((config, rank))
        scored.sort(key=lambda cs: cs[1], reverse=True)
        return scored


#: Stage attributes a pipeline overrides for the duration of one stage.
_STAGE_ATTRS = (
    "max_evals",
    "_eval_cache",
    "_cache_pins",
    "cache_evaluations",
    "_nested",
    "_nondeterministic",
    "_repeats_eff",
    "_demo_rows",
    "_budget",
    "_checkpoint",
    "_trial_rows",
    "_constraint_base",
    "constraints",
    "objective",
    "margin",
    "_untuned_rows",
    "agent_factory",
    "candidate_workers",
    "_workers",
    "on_trial",
)


class PipelineOptimizer(Optimizer):
    """Run several optimizers in sequence, threading the best config forward.

    Each stage starts from the previous stage's best configuration (applied to
    the live agent), so you can, e.g., first bootstrap few-shot examples, then
    rewrite prompts with the LLM judge, then tune temperature.

    The pipeline owns the run-level decisions: the automatic hold-out split,
    the non-determinism check (stages inherit the verdict and the repeat
    count), and the one final verdict on the cumulative configuration. Budget
    a stage leaves unused -- a few-shot stage on an agent with no few-shot
    knob uses none of it -- is carried forward to the stages after it, always
    within the pipeline's own ``max_evals``.
    """

    strategy_name = "pipeline"

    def __init__(self, harness: EvaluationHarness, stages: list[Optimizer], **kw: Any):
        super().__init__(harness, **kw)
        if not stages:
            raise ValueError("PipelineOptimizer requires at least one stage")
        self.stages = stages

    def _tunable_names(self, target: OptimizableAgent) -> list[str]:
        names: list[str] = []
        for stage in self.stages:
            tunable = getattr(stage, "_tunable_names", None)
            if not callable(tunable):
                continue
            try:
                found = tunable(target)
            except Exception:
                continue
            names.extend(n for n in found if n not in names)
        return names

    def _run_optimize(
        self,
        agent: Any,
        dataset: GoldenDataset,
        *,
        val_dataset: GoldenDataset | None = None,
        runner: Any = None,
        components: dict[str, Any] | None = None,
        parameters: list[Parameter] | None = None,
    ) -> OptimizationResult:
        target = wrap(agent, runner=runner, components=components, parameters=parameters)
        if not dataset:
            raise ValueError("Cannot optimize against an empty dataset")
        inner = getattr(self, "_cv_inner", False)  # one search of a cross-validated run
        if self._wants_cv(False, val_dataset):
            return self._optimize_cv(target, dataset)
        if not inner:
            self._require_tunable(target)
        self._rng = random.Random(self.seed)
        self._demo_rows = {}
        if inner:
            train, holdout, auto = dataset, None, False
        else:
            train, holdout, auto = self._divide(dataset, val_dataset)
        # One cache for every stage: a stage's baseline, the previous winner, is then a hit.
        with self._owned_run(train, target):
            return self._run_pipeline(target, train, holdout, auto, inner)

    def _run_pipeline(
        self,
        target: OptimizableAgent,
        train: GoldenDataset,
        holdout: GoldenDataset | None,
        auto: bool,
        inner: bool,
    ) -> OptimizationResult:
        baseline_snapshot: dict[str, Any] | None = None
        state: _SearchState | None = None
        baseline_score = 0.0
        try:
            baseline_snapshot = target.snapshot()
            if self._budget is not None and not inner:
                self._budget.reserve = lambda: self._verdict_reserve(train, holdout)
            baseline_report, baseline_rows = self._measure_baseline(
                target, train, constraints=True, probe=not inner
            )
            baseline_score = baseline_report.score
            if self.verbose:
                logger.info(
                    "[%s] baseline score=%.4f (%d stage(s), search budget: up to %d evals)",
                    self.strategy_name,
                    baseline_score,
                    len(self.stages),
                    self.max_evals,
                )
            # Kept current, so an interruption can report what the finished stages found.
            state = _SearchState(
                best_config={},
                best_score=baseline_score,
                best_report=None,
                baseline_snapshot=baseline_snapshot,
                history=[],
                best_rows=baseline_rows,
                baseline_costs=self._costs([baseline_report]),
            )
            recommendations = self._run_stages(target, train, state)
            if not inner:
                self._disarm_budget()
            apply_over(target, baseline_snapshot, state.best_config)
            state.best_rows = row_scores(state.best_report) if state.best_config else baseline_rows
            state.best_costs = (
                self._costs([state.best_report]) if state.best_config else state.baseline_costs
            )
            gate = self._conclude(
                target,
                train,
                holdout,
                auto,
                baseline_report,
                baseline_rows,
                state,
                assess=not inner,
            )
            recommendations, untuned = self._remarks(
                target, state, gate, recommendations, owner=True
            )
            # Deduplicated, so a suggestion repeated by several stages appears once.
            result = self._build_result(
                state, baseline_score, baseline_snapshot, gate, dedup(recommendations), untuned
            )
            if self.verbose:
                logger.info("[%s] %r", self.strategy_name, result)
            return result
        except BaseException as exc:
            self._adopt_stage_partial(state, exc)
            self._abandon(target, baseline_snapshot, state, baseline_score, exc)
            raise

    def _run_stages(
        self, target: OptimizableAgent, train: GoldenDataset, state: _SearchState
    ) -> list[str]:
        """Run each stage from the cumulative best so far; return their recommendations."""
        recommendations: list[str] = []
        carried = 0
        for index, stage in enumerate(self.stages, start=1):
            # One budget: the pipeline never exceeds its own max_evals, whatever each stage's.
            remaining = self.max_evals - len(state.history)
            if remaining <= 0 or self._out_of_budget(state):
                break
            if self.verbose:
                self._log_stage_start(index, stage, state)
            allowance = min(stage.max_evals + carried, remaining)
            result, failure = self._run_stage(stage, allowance, target, train)
            if result is not None:
                state.history.extend(result.history)
            if isinstance(failure, _BudgetStop):
                break  # not a failed stage: the run's budget ran out before it could start
            if failure is not None:
                recommendations.append(self._stage_failed(index, stage, failure))
                continue
            assert result is not None
            recommendations.extend(result.recommendations)
            carried = max(0, allowance - len(result.history))
            self._absorb(state, result)
        return recommendations

    @staticmethod
    def _absorb(state: _SearchState, result: OptimizationResult) -> None:
        """Carry a stage's accepted configuration into the cumulative best."""
        if result.best_config:
            state.best_score = result.best_score
            state.best_config.update(result.best_config)
            state.best_report = result.best_report or state.best_report

    def _run_stage(
        self, stage: Optimizer, allowance: int, target: OptimizableAgent, train: GoldenDataset
    ) -> tuple[OptimizationResult | None, Exception | None]:
        """``(the stage's result, or its partial one; what it failed with, if anything)``.

        A stage applies its best in place. One that fails -- its baseline
        throttled away, say -- restored the agent to what it began with (the
        previous stages' winner) before raising, so the earlier results still
        stand and the pipeline judges what there is.
        """
        saved = self._lend(stage, allowance)
        try:
            return stage.optimize(target, train), None
        except (FatalEvaluationError, ParameterWriteError):
            raise  # nothing later can run either: a judge that cannot grade, an agent not put back
        except Exception as exc:
            return getattr(exc, "partial_result", None), exc
        finally:
            self._reclaim(stage, saved)

    def _lend(self, stage: Optimizer, allowance: int) -> dict[str, Any]:
        """Hand ``stage`` the pipeline's run for one stage; return what to give back.

        ``getattr``, because a stage may be a minimal subclass that skipped
        ``__init__``. A pipeline-level ``cache_evaluations=False`` reaches the
        stages: with the shared cache merely absent, a stage's own default would
        quietly build a private cache and reuse repeated configurations anyway.
        A stage's own opt-out inside a caching pipeline is still respected. The
        stages share one spend, one trial log and one progress callback, and
        the pipeline's constraints and objective against the pipeline's
        baseline: each stage's own starting point would let a regression creep
        in one step per stage.
        """
        saved = {name: getattr(stage, name, _MISSING) for name in _STAGE_ATTRS}
        own_flag = saved["cache_evaluations"]
        stage.max_evals = allowance
        stage._eval_cache = self._eval_cache
        stage._cache_pins = self._cache_pins
        stage.cache_evaluations = (
            own_flag is not _MISSING and bool(own_flag) and self.cache_evaluations
        )
        stage._nested = True
        stage._nondeterministic = self._nondeterministic
        stage._repeats_eff = self._repeats()
        stage._demo_rows = self._demo_rows
        stage._budget = self._budget
        stage._checkpoint = self._checkpoint
        stage._trial_rows = self._trial_rows
        stage.constraints = self.constraints
        if self.agent_factory is not None:
            stage.agent_factory = self.agent_factory
            stage.candidate_workers = self.candidate_workers
            stage._workers = self._workers
        stage._constraint_base = self._constraint_base
        stage.objective, stage.margin = self.objective, self.margin
        stage._untuned_rows = self._untuned_rows
        if self.on_trial is not None and saved["on_trial"] in (_MISSING, None):
            stage.on_trial = self.on_trial
        return saved

    def _reclaim(self, stage: Optimizer, saved: dict[str, Any]) -> None:
        """Take back what :meth:`_lend` handed over, keeping what the stage learned."""
        if getattr(stage, "_workers", None) is not None:
            self._workers = stage._workers  # built once, reused by later stages
        if getattr(stage, "_nondeterministic", False) and not self._nondeterministic:
            # Found part-way (a candidate that did not reproduce): later stages must know.
            self._nondeterministic = True
            self._repeats_eff = max(1, int(getattr(stage, "_repeats_eff", 1) or 1))
        for name, value in saved.items():
            if value is not _MISSING:
                setattr(stage, name, value)
            elif name in vars(stage):
                delattr(stage, name)

    def _log_stage_start(self, index: int, stage: Optimizer, state: _SearchState) -> None:
        """Mark a stage transition in the verbose log.

        The pipeline does not run the base class's verbose start, trial and
        finish logging for itself (each stage logs its own trials against its
        own budget), so without this line a long default pipeline -- bootstrap,
        then prompts, then models, then tools -- reads as one unexplained pause
        between each stage's own output.
        """
        logger.info(
            "[%s] stage %d/%d (%s) starting: %d/%d evals used so far (%.1fs elapsed)",
            self.strategy_name,
            index,
            len(self.stages),
            stage.strategy_name,
            len(state.history),
            self.max_evals,
            time.perf_counter() - self._run_started_at,
        )

    def _stage_failed(self, index: int, stage: Optimizer, failure: Exception) -> str:
        note = (
            f"Pipeline: stage {index}/{len(self.stages)} "
            f"({stage.strategy_name}) failed with "
            f"{type(failure).__name__}: {failure}. It was skipped; the "
            "results of the other stages were kept."
        )
        logger.warning("[%s] %s", self.strategy_name, note)
        return note

    @staticmethod
    def _adopt_stage_partial(state: _SearchState | None, exc: BaseException) -> None:
        """Replace an interrupted stage's partial result with the pipeline's.

        The stage's covers its own trials only. The pipeline's covers every
        stage, and takes the interrupted stage's trials and best-so-far with it:
        they are in neither the combined history nor the cumulative best yet,
        and with a one-stage pipeline they are the whole run.
        """
        stage_partial = detach_partial(exc)
        if stage_partial is None or state is None:
            return
        adopt_trials(state, stage_partial)
        state.best_config = {**state.best_config, **stage_partial.rejected_config}

    def _search(
        self, target: OptimizableAgent, dataset: GoldenDataset, state: _SearchState
    ) -> None:  # pragma: no cover
        raise NotImplementedError("PipelineOptimizer overrides optimize() directly")


def make_default_optimizer(
    harness: EvaluationHarness,
    *,
    judge: Any = None,
    max_evals: int = 60,
    seed: int | None = 0,
    verbose: bool = False,
    min_improvement: float | None = None,
    suggest_tools: bool | None = None,
    proposer_judge: Any = None,
    alpha: float | None = None,
    repeats: int | None = None,
    holdout_fraction: float | None = None,
    allow_small_sample: bool | None = None,
    max_agent_calls: int | None = None,
    max_seconds: float | None = None,
    max_tokens: int | None = None,
    max_cost: float | None = None,
    on_trial: Callable[[Trial], Any] | None = None,
    checkpoint_path: str | Path | None = None,
    **options: Any,
) -> PipelineOptimizer:
    """Build a sensible "do all the optimizations" pipeline.

    Stages: bootstrap few-shot examples, then coordinate-ascent over prompts
    (LLM-judge-driven when a ``judge`` is supplied), then grid over models /
    hyperparameters / routing, then coordinate-ascent over tools/skills
    (drop-one ablation, plus judge-driven new-tool *suggestions* when a judge is
    supplied). Budget is split across the four stages, and whatever a stage
    leaves unused (an agent with no few-shot knob, say) goes to the stages
    after it. The grid stage sweeps knob by knob when the full product does
    not fit its share, so no model, hyperparameter or routing knob is silently
    left untried. Its ``max_configs`` is the overall budget: the stage's real
    limit is the allowance the pipeline hands it (its share plus what earlier
    stages left).

    ``suggest_tools`` controls whether the pipeline records advisory new-tool/skill
    recommendations: ``None`` (default) auto-enables it whenever a ``judge`` is
    supplied; pass ``True``/``False`` to force it on or off.

    ``proposer_judge`` is a separate judge used for critique and prompt
    rewriting, so the model that writes a candidate is not the one that scores
    it (see :class:`Optimizer`).

    ``alpha``, ``repeats``, ``holdout_fraction`` and ``allow_small_sample`` are
    passed to every stage and the pipeline (see :class:`Optimizer`); ``None``
    keeps the library default.

    ``max_agent_calls``, ``max_seconds``, ``max_tokens``, ``max_cost``,
    ``on_trial`` and ``checkpoint_path`` are run-level and belong to the
    pipeline: one budget, one progress callback and one trial log cover every
    stage. Any other keyword (``holdout_mde``, ``validation_gate``,
    ``correct_multiple_comparisons``, ...) is passed to every stage and the
    pipeline, so an unknown one fails as a ``TypeError`` naming it.
    """
    check_budget("max_evals", max_evals)
    per_stage = max(5, max_evals // 4)
    common: dict[str, Any] = {"seed": seed, "judge": judge, "verbose": verbose}
    if proposer_judge is not None:
        common["proposer_judge"] = proposer_judge
    if min_improvement is not None:
        common["min_improvement"] = min_improvement
    for name, value in (
        ("alpha", alpha),
        ("repeats", repeats),
        ("holdout_fraction", holdout_fraction),
        ("allow_small_sample", allow_small_sample),
    ):
        if value is not None:
            common[name] = value
    common.update(options)
    run_level: dict[str, Any] = {
        "max_agent_calls": max_agent_calls,
        "max_seconds": max_seconds,
        "max_tokens": max_tokens,
        "max_cost": max_cost,
        "on_trial": on_trial,
        "checkpoint_path": checkpoint_path,
    }
    suggest = (judge is not None) if suggest_tools is None else suggest_tools
    stages: list[Optimizer] = [
        BootstrapFewShotOptimizer(harness, max_evals=per_stage, **common),
        CoordinateAscentOptimizer(
            harness,
            max_evals=per_stage,
            kinds=(ParameterKind.PROMPT,),
            **common,
        ),
        GridSearchOptimizer(harness, max_evals=per_stage, max_configs=max_evals, **common),
        CoordinateAscentOptimizer(
            harness,
            max_evals=per_stage,
            kinds=(ParameterKind.TOOL, ParameterKind.SKILL),
            suggest_tools=suggest,
            **common,
        ),
    ]
    return PipelineOptimizer(
        harness, stages, max_evals=max_evals, suggest_tools=suggest, **common, **run_level
    )


def check_budget(name: str, value: Any) -> None:
    """Refuse a budget that is not a positive integer, before any work starts.

    ``max_evals=-1`` used to run as if unbounded for a grid, and ``0`` as "do
    nothing and report the baseline as the result" -- neither is what a caller
    who typed it could have wanted, and both looked like a completed run.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def check_positive_number(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}")


def check_run_budgets(
    max_evals: Any,
    max_agent_calls: Any,
    max_tokens: Any,
    max_seconds: Any,
    max_cost: Any,
) -> None:
    """Refuse a trial budget or run budget that could not mean what was typed."""
    check_budget("max_evals", max_evals)
    if max_agent_calls is not None:
        check_budget("max_agent_calls", max_agent_calls)
    if max_tokens is not None:
        check_budget("max_tokens", max_tokens)
    if max_seconds is not None:
        check_positive_number("max_seconds", max_seconds)
    if max_cost is not None:
        check_positive_number("max_cost", max_cost)


def check_measurement_options(
    *,
    holdout_mde: Any,
    on_trial: Any,
    alpha: Any,
    repeats: Any,
    holdout_fraction: Any,
    min_holdout_rows: Any,
    min_improvement: Any,
) -> None:
    """Refuse an out-of-range setting of how candidates are measured and compared."""
    if holdout_mde is not None and not 0.0 < holdout_mde <= 1.0:
        raise ValueError(f"holdout_mde must be in (0, 1] or None, got {holdout_mde!r}")
    if on_trial is not None and not callable(on_trial):
        raise TypeError("on_trial must be callable")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if repeats is not None:
        check_budget("repeats", repeats)
    if not 0.0 <= holdout_fraction < 1.0:
        raise ValueError(f"holdout_fraction must be in [0, 1), got {holdout_fraction!r}")
    check_budget("min_holdout_rows", min_holdout_rows)
    if min_improvement < 0:
        raise ValueError(f"min_improvement must be >= 0, got {min_improvement!r}")


def check_objective(objective: Any, margin: Any) -> None:
    if objective not in ("score", "cost"):
        raise ValueError(f"objective must be 'score' or 'cost', got {objective!r}")
    number = isinstance(margin, (int, float)) and not isinstance(margin, bool)
    if not number or not 0 < margin < math.inf:
        raise ValueError(f"margin must be a number above 0, got {margin!r}")


def check_scores_for(objective: str, harness: EvaluationHarness) -> None:
    """Refuse a search for cost by a score that can be less than 0: the test that the
    score holds rests on the most a row can lose, which it takes to be 1."""
    for metric in harness.metrics if objective == "cost" else ():
        if metric.name == harness.primary_metric and lowest_score(metric) < 0:
            raise ValueError(
                f"objective='cost' needs scores from 0 to 1, and {metric.name!r} can be as low "
                f"as {lowest_score(metric):g}: search with a reward that has no bounds"
            )


def check_verification(verify: Any, cv_folds: Any) -> None:
    if verify not in ("holdout", "cv"):
        raise ValueError(f"verify must be 'holdout' or 'cv', got {verify!r}")
    if isinstance(cv_folds, bool) or not isinstance(cv_folds, int) or cv_folds < 2:
        raise ValueError(f"cv_folds must be an integer of at least 2, got {cv_folds!r}")


def apply_over(target: OptimizableAgent, snapshot: dict[str, Any], config: dict[str, Any]) -> None:
    """Restore ``snapshot`` on ``target``, then apply ``config`` on top of it."""
    target.restore(snapshot)
    if config:
        target.apply(config)


def detach_partial(exc: BaseException) -> Any:
    """Take the partial result a nested run attached to ``exc``: an outer one replaces it."""
    attached = getattr(exc, "partial_result", None)
    if attached is not None:
        try:
            exc.partial_result = None  # type: ignore[attr-defined]
        except Exception:
            pass
    return attached


def adopt_trials(state: _SearchState, interrupted: Any) -> None:
    """Add the trials of an interrupted nested run that ``state`` does not hold yet."""
    known = {id(trial) for trial in state.history}
    state.history.extend(t for t in interrupted.history if id(t) not in known)


def comparison_fields(comparison: PairedComparison | None) -> dict[str, Any]:
    """The result fields a verdict's paired comparison fills in."""
    if comparison is None:
        return {"delta": None, "p_value": None, "ci_low": None, "ci_high": None, "n_rows": 0}
    return {
        "delta": comparison.delta,
        "p_value": comparison.p_value,
        "ci_low": comparison.ci_low,
        "ci_high": comparison.ci_high,
        "n_rows": comparison.n_rows,
    }


def fold_agreement(fold_configs: list[dict[str, Any]], applied: dict[str, Any]) -> float | None:
    """Share of the folds whose own search arrived at ``applied``."""
    if not fold_configs:
        return None
    wanted = config_key(applied)
    return sum(1 for config in fold_configs if config_key(config) == wanted) / len(fold_configs)


def paired_means(
    untuned: Sequence[float | None], tuned: Sequence[float | None]
) -> tuple[float | None, float | None]:
    """Each side's mean over the rows both scored."""
    scored = [
        (u, t) for u, t in zip(untuned, tuned, strict=False) if u is not None and t is not None
    ]
    if not scored:
        return None, None
    return sum(u for u, _ in scored) / len(scored), sum(t for _, t in scored) / len(scored)


def compose(snapshot: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """The live state ``config`` produces on top of ``snapshot``."""
    if not config:
        return snapshot
    return {**snapshot, **config}


def same(a: Any, b: Any) -> bool:
    """Equality that never raises (live objects may compare badly)."""
    try:
        return bool(a == b)
    except Exception:
        return a is b


def input_of(example: Example) -> Any:
    """The grouping key that matches :meth:`GoldenDataset.overlap`: the row's input."""
    return example.inputs


def is_plain_data(value: Any) -> bool:
    """Whether ``value`` is plain data all the way down (tuples included).

    Only such a value means the same thing in another process. A container
    holding a live object renders by class name, so two different tools would
    share one rendering -- and one cached score.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return True
    if isinstance(value, (list, tuple)):
        return all(is_plain_data(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and is_plain_data(v) for k, v in value.items())
    return False


def jsonable(value: Any) -> Any:
    """``value`` as plain JSON data; anything else becomes its description."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    return describe(value)


def fingerprint(snapshot: dict[str, Any] | None) -> dict[str, str]:
    """``{parameter: short hash}`` for the plain-data values of a snapshot.

    Live objects (tools) are left out: they render by identity, so their hash
    would differ on every run and say nothing.
    """
    out: dict[str, str] = {}
    for name, value in (snapshot or {}).items():
        mark = fingerprint_value(value)
        if mark is not None:
            out[name] = mark
    return out


def fingerprint_value(value: Any) -> str | None:
    """A short stable hash of a plain-data parameter value, else ``None``."""
    if not (is_exportable(value) or isinstance(value, tuple)):
        return None
    try:
        text = json.dumps(canonical(jsonable(value)), sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def canonical(value: Any) -> Any:
    """``value`` with whole numbers written one way, for hashing.

    ``0`` and ``0.0`` are the same temperature. JSON writes them differently,
    so a config tuned at ``temperature=0`` reported drift against an agent
    holding ``0.0``. Booleans are left alone: ``True`` is not ``1`` here.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer() and abs(value) < 2**53:
        return int(value)
    if isinstance(value, list):
        return [canonical(v) for v in value]
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    return value


class TunedConfig(dict[str, Any]):
    """A flat ``{parameter: value}`` config that remembers where it came from.

    Returned by :func:`load_tuned_config`. It is a plain ``dict`` in every
    respect; :attr:`provenance` carries the file's ``_provenance`` block (empty
    for a hand-written file), and :meth:`check_baseline` compares the baseline
    the config was tuned against with an agent it is about to be applied to.
    """

    provenance: dict[str, Any]

    def __init__(self, *args: Any, provenance: dict[str, Any] | None = None, **kw: Any):
        super().__init__(*args, **kw)
        self.provenance = dict(provenance or {})

    def check_baseline(self, agent: Any) -> list[str]:
        """Parameters whose live value is neither the tuned-against baseline nor the tuned value.

        ``best_config`` is a set of changes *relative to the agent that was
        tuned*. Applied to an agent whose other prompts or models have since
        changed, it produces a combination nobody measured. Returns the names
        that drifted (empty when the file carries no fingerprint, or nothing
        drifted). ``agent`` is an :class:`OptimizableAgent` or anything with a
        ``snapshot()``.
        """
        recorded = self.provenance.get("baseline_fingerprint") or {}
        if not isinstance(recorded, dict) or not recorded:
            return []
        try:
            live = agent.snapshot()
        except Exception:
            return []
        drifted: list[str] = []
        for name, mark in recorded.items():
            if name not in live:
                continue
            current = fingerprint_value(live[name])
            if current is None or current == mark:
                continue
            if name in self and fingerprint_value(self[name]) == current:
                continue  # already holds the tuned value
            drifted.append(name)
        return sorted(drifted)


def value_key(value: Any) -> str:
    try:
        return repr(value)
    except Exception:
        return f"<{type(value).__name__}@{id(value)}>"


def parse_constraints(constraints: Any) -> dict[str, tuple[str, float, bool]]:
    """Normalise ``constraints`` to ``{measure: (op, limit, relative)}``."""
    if not constraints:
        return {}
    if not isinstance(constraints, dict):
        raise ValueError("constraints must be a mapping of measure name to (op, limit)")
    return {str(name): parse_constraint(name, spec) for name, spec in constraints.items()}


def parse_constraint(name: Any, spec: Any) -> tuple[str, float, bool]:
    """One constraint's ``(op, limit[, mode])`` as ``(op, limit, relative)``."""
    if not isinstance(spec, (tuple, list)) or len(spec) not in (2, 3):
        raise ValueError(
            f"constraint {name!r} must be (op, limit) or (op, limit, 'absolute'), got {spec!r}"
        )
    op, limit = spec[0], spec[1]
    mode = spec[2] if len(spec) == 3 else "relative"
    if op not in ("<=", ">="):
        raise ValueError(f"constraint {name!r}: op must be '<=' or '>=', got {op!r}")
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit != limit:
        raise ValueError(f"constraint {name!r}: limit must be a number, got {limit!r}")
    if mode not in ("relative", "absolute"):
        raise ValueError(
            f"constraint {name!r}: mode must be 'relative' or 'absolute', got {mode!r}"
        )
    return (op, float(limit), mode == "relative")


def measure(report: EvaluationReport, name: str) -> float | None:
    """A secondary measure of one dataset pass, by constraint name."""
    if name == "latency":
        return float(report.avg_latency)
    if name == "latency_p95":
        return p95_latency(report)
    usage = report.usage or {}
    if name in _AGENT_COST and "partial_cost_usd" in usage:
        return None  # what is known of it would pass for less than was spent
    if name in _SPEND_MEASURES:
        return spend(usage, name)
    if name in report.aggregate:
        return None if name in report.unmeasured_metrics else float(report.aggregate[name])
    if name in usage:
        return float(usage[name])
    return None


def why_unmeasured(report: EvaluationReport, name: str) -> str:
    """Why :func:`measure` found nothing under ``name`` in the baseline's report."""
    if name in report.unmeasured_metrics:
        errors = [row.metric_errors[name] for row in report.results if name in row.metric_errors]
        return " ".join(["the metric failed on every row of the baseline run.", *errors[:1]])
    if name in _AGENT_COST and "partial_cost_usd" in report.usage:
        return (
            "only a part of what the baseline run cost is known; register a price for each model "
            "the agent calls with adapt_agent.optimization.pricing.set_model_prices."
        )
    return (
        "the baseline run reported no such measure. Use 'latency', 'latency_p95', 'cost', "
        "'tokens' (the agent's own), 'judge_cost', 'judge_tokens', 'total_cost', "
        "'total_tokens' (agent plus judge), the name of one of the harness's metrics, or a "
        "key of EvaluationReport.usage."
    )


def p95_latency(report: EvaluationReport) -> float | None:
    latencies = sorted(r.latency for r in report.results if r.latency is not None)
    if not latencies:
        return None
    return float(latencies[min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)])


_SPEND_MEASURES = frozenset(
    {"cost", "tokens", "judge_cost", "judge_tokens", "total_cost", "total_tokens"}
)
#: The measures that the agent's own cost is part of.
_AGENT_COST = frozenset({"cost", "cost_usd", "total_cost"})


def spend(usage: dict[str, Any], name: str) -> float | None:
    """One of the spend measures in ``usage`` (``None``: not reported).

    ``cost`` / ``tokens`` are the agent's own: what the configuration will
    cost where it is deployed, with no judge beside it. ``judge_*`` is what
    grading it cost, ``total_*`` the two together (whichever were reported).
    ``total_tokens`` is also a usage key some agents report (their own total).
    That figure is the agent's part when present, so a run with no judge usage
    reads exactly what it always did.
    """
    if name == "cost":
        return usage_cost(usage)
    if name == "tokens":
        return usage_tokens(usage)
    if name == "judge_cost":
        return usage_cost(usage, "judge_")
    if name == "judge_tokens":
        return usage_tokens(usage, "judge_")
    if name == "total_cost":
        return reported_sum(usage_cost(usage), usage_cost(usage, "judge_"))
    own = float(usage["total_tokens"]) if "total_tokens" in usage else usage_tokens(usage)
    return reported_sum(own, usage_tokens(usage, "judge_"))


def usage_cost(usage: dict[str, Any], prefix: str = "") -> float | None:
    key = f"{prefix}cost_usd"
    return float(usage[key]) if key in usage else None


def usage_tokens(usage: dict[str, Any], prefix: str = "") -> float | None:
    """Input plus output tokens when either is reported, else the reported total."""
    if f"{prefix}input_tokens" in usage or f"{prefix}output_tokens" in usage:
        return float(
            usage.get(f"{prefix}input_tokens", 0.0) + usage.get(f"{prefix}output_tokens", 0.0)
        )
    key = f"{prefix}total_tokens"
    return float(usage[key]) if key in usage else None


def row_costs(report: EvaluationReport | None) -> list[float | None] | None:
    """What the agent's run on each row cost, by dataset row.

    ``None`` for a row whose run failed: it is left out of both sides of a
    comparison. NaN for one that succeeded and did not say, so that nothing
    computed from it passes for a known cost. Returns ``None`` when the report
    does not hold every row (see
    :func:`~adapt_agent.optimization.significance.row_scores`).
    """
    if report is None or not 0 < report.n_evaluated <= len(report.results):
        return None
    costs: list[float | None] = [None] * report.n_evaluated
    for result in report.results:
        if not result.error and 0 <= result.index < len(costs):
            cost = usage_cost(result.usage or {})
            costs[result.index] = math.nan if cost is None else cost
    return costs


def check_costs(costs: list[float | None] | None, report: EvaluationReport) -> None:
    """Refuse a run for cost whose baseline did not say what its runs cost."""
    known = [cost for cost in costs or () if cost is not None]
    if known and not any(math.isnan(cost) for cost in known):
        return
    missing = sum(1 for cost in known if math.isnan(cost)) or report.n_evaluated
    raise ValueError(
        f"objective='cost' needs the cost of every run, but {missing} of the baseline's "
        f"{report.n_evaluated} did not report one (cost_usd); register a price for each model "
        "the agent calls with adapt_agent.optimization.pricing.set_model_prices, and keep every "
        "row with EvaluationHarness(max_results=)"
    )


def cost_pair(
    before: Sequence[float | None] | None, after: Sequence[float | None] | None
) -> tuple[float, float] | None:
    """The mean cost of a run on each side, over the rows that ran on both
    (NaN if one did not say what it cost); ``None`` when there are none."""
    first, second = paired_means(before or (), after or ())
    return None if first is None or second is None else (first, second)


def saving_p_value(
    before: Sequence[float | None], after: Sequence[float | None], *, seed: int | None = 0
) -> float:
    """One-sided p-value that a run costs less on the ``after`` side, row by row.

    The sign-flip test on what each row saved. An agent's cost varies from run
    to run, so the cheapest of a few configurations that all cost the same comes
    out cheaper than the first more often than not. ``1.0`` when a cost is not
    known, or no row ran on both sides.
    """
    saved = [b - a for b, a in zip(before, after, strict=False) if b is not None and a is not None]
    largest = max((abs(s) for s in saved), default=0.0)
    if not largest > 0 or any(math.isnan(s) for s in saved):
        return 1.0
    return sign_flip_p_value([s / largest for s in saved], seed=seed)  # sums of cents would round


def mean_cost(costs: Sequence[float | None] | None) -> float:
    """The mean of the known costs; infinite when one is not known, or none is."""
    pair = cost_pair(costs, costs)
    return math.inf if pair is None or math.isnan(pair[0]) else pair[0]


def known_cost(costs: Sequence[float | None] | None) -> float | None:
    mean = mean_cost(costs)
    return None if math.isinf(mean) else mean


def fmt_change(before: float | None, after: float | None) -> str:
    """``$0.0021 -> $0.0009 (-57%)``."""
    if before is None or after is None:
        return "unknown"
    change = f" ({after / before - 1:+.0%})" if before else ""
    return f"${before:.6g} -> ${after:.6g}{change}"


def reported_sum(*values: float | None) -> float | None:
    """The sum of the values that were reported (``None`` when none were)."""
    parts = [value for value in values if value is not None]
    return sum(parts) if parts else None


def config_key(config: dict[str, Any]) -> str:
    return repr(sorted(config.items(), key=lambda kv: kv[0]))


def spread(n: int, k: int) -> list[int]:
    """``k`` indices spread evenly over ``range(n)`` (all of them when ``k >= n``)."""
    if k >= n:
        return list(range(n))
    if k == 1:
        return [n // 2]
    picked = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
    return picked


def fmt_p(p_value: float | None) -> str:
    return "n/a" if p_value is None else f"{p_value:.4g}"


def mean_score(reports: Sequence[EvaluationReport]) -> float:
    return sum(r.score for r in reports) / len(reports) if reports else 0.0


def mean_aggregate(reports: Sequence[EvaluationReport]) -> dict[str, float]:
    if len(reports) == 1:
        return dict(reports[0].aggregate)
    names = {name for r in reports for name in r.aggregate}
    return {
        name: sum(r.aggregate.get(name, 0.0) for r in reports) / len(reports)
        for name in sorted(names)
    }


def dedup(values: list[Any]) -> list[Any]:
    """Order-preserving de-duplication tolerant of unhashable values."""
    out: list[Any] = []
    seen_hashable: set[Any] = set()
    for v in values:
        try:
            if v in seen_hashable:
                continue
            seen_hashable.add(v)
        except TypeError:
            if v in out:
                continue
        out.append(v)
    return out


def is_exportable(value: Any) -> bool:
    """Can ``value`` survive a YAML/JSON round trip **as itself**?

    Note the tuple exclusion. Both encoders write a tuple as a sequence and read
    it back as a ``list``, so exporting one would change the winning value's type
    on reload -- and a setter or framework field expecting a tuple would then
    receive a list. The invariant here is that everything in the config body
    applies cleanly, so a tuple is described rather than exported.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return True
    if isinstance(value, tuple):
        return False
    if isinstance(value, list):
        return all(is_exportable(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and is_exportable(v) for k, v in value.items())
    return False


def describe(value: Any) -> str:
    """A stable, readable identifier for a live object, for the review diff."""
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(describe(v) for v in value) + "]"
    module = getattr(value, "__module__", None)
    name = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
    if name:
        return f"{module}:{name}" if module else str(name)
    return f"<{type(value).__name__}>"


def exports_as_itself(name: str, value: Any, namespaces: set[str]) -> bool:
    """Whether ``name`` and ``value`` would reload from an exported file as themselves.

    Four kinds would not, and are described in the file instead:

    * a name in the ``_provenance`` component: the file's own metadata block,
      which :func:`load_tuned_config` skips (and JSON would overwrite);
    * a bare name that is also a component prefix (``{"agent": 1,
      "agent.temperature": 0.2}``). It cannot share the top level with its own
      namespace: written first it was indexed into as a mapping, written
      second it overwrote the component's knobs, depending only on dict order;
    * a bare name holding a mapping, indistinguishable from a component
      section on reload (``apply()`` would then skip it);
    * a live object, such as a ``TOOL``/``SKILL`` parameter's callables or SDK
      objects. No encoder can write one, and a stand-in string would corrupt
      the agent if ``apply()`` later wrote it back over the real tool list.
    """
    component, _, knob = name.partition(".")
    if component == _PROVENANCE_KEY:
        return False
    if not knob and (name in namespaces or isinstance(value, dict)):
        return False
    return is_exportable(value)


def refuse_lossy_export(destination: Path, nested: dict[str, Any], reloaded: Any) -> None:
    """Raise, before anything is written, if the file would not read back as ``nested``.

    A value the format cannot hand back as itself would otherwise be
    discovered at the next deploy, as a different agent.
    """
    round_trip = {k: v for k, v in (reloaded or {}).items() if k != _PROVENANCE_KEY}
    if round_trip == nested:
        return
    changed = sorted(
        key for key in set(nested) | set(round_trip) if nested.get(key) != round_trip.get(key)
    )
    raise ValueError(
        f"Refusing to write {destination}: the configuration would not read back "
        f"as itself in this format (changed under: {changed}). Export to "
        f"{'YAML' if destination.suffix.lower() == '.json' else 'JSON'} instead."
    )


def load_tuned_config(path: str | Path, *, agent: Any = None) -> TunedConfig:
    """Load a file written by :meth:`OptimizationResult.to_config` as a flat config.

    Flattens ``{component: {knob: value}}`` back to the ``"<component>.<knob>"``
    keys :meth:`OptimizableAgent.apply` expects, closing the loop::

        target.apply(load_tuned_config("specialists/.config/tuned.yaml"))

    ``apply`` is strict by default, so a key that no longer names a parameter
    (a knob renamed by a framework upgrade), a read-only parameter or an
    out-of-bounds value raises there instead of being skipped.

    A scalar at the top level is taken as an already-flat entry, so a hand-edited
    file mixing both shapes still loads. A ``.json`` file is read with the JSON
    parser and anything else with YAML -- one YAML parser for both used to hand
    back ``5e-05`` from a JSON export as the *string* ``"5e-05"``. The
    ``_provenance`` block is not applied as a component; it is kept on the
    returned :class:`TunedConfig` as ``.provenance``.

    Args:
        path: The exported file.
        agent: Optional :class:`OptimizableAgent` the config is about to be
            applied to. When given, a ``UserWarning`` names every parameter
            whose live value is no longer the baseline the config was tuned
            against (see :meth:`TunedConfig.check_baseline`).

    Raises:
        ValueError: If the file does not contain a mapping, or was written by
            a newer layout (``schema_version``) than this release understands.
    """
    loaded = read_tuned_file(Path(path))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} does not contain a mapping of components to parameters")
    provenance = loaded.get(_PROVENANCE_KEY)
    provenance = dict(provenance) if isinstance(provenance, dict) else {}
    check_schema_version(path, provenance.get("schema_version"))
    flat = TunedConfig(flat_entries(loaded), provenance=provenance)
    if agent is not None:
        drifted = flat.check_baseline(agent)
        if drifted:
            warnings.warn(
                f"{path} was tuned against a different baseline: {', '.join(drifted)} no "
                "longer hold(s) the value the tuning run started from. Applying it gives a "
                "combination that was never measured; re-run the optimisation or review the "
                "file.",
                UserWarning,
                stacklevel=2,
            )
    return flat


def read_tuned_file(source: Path) -> Any:
    """Parse ``source``: with the JSON parser for ``.json``, with YAML otherwise."""
    text = source.read_text(encoding="utf-8")
    if source.suffix.lower() == ".json":
        return json.loads(text)
    import yaml

    return yaml.safe_load(text)


def check_schema_version(path: str | Path, version: Any) -> None:
    """Refuse a file written by a newer layout than this release understands."""
    if isinstance(version, int) and not isinstance(version, bool):
        if version > CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"{path} was written with config schema_version={version}, but this release "
                f"of adapt-agent reads up to {CONFIG_SCHEMA_VERSION}. Upgrade adapt-agent."
            )


def flat_entries(loaded: dict[str, Any]) -> dict[str, Any]:
    """``{component: {knob: value}}`` as ``"<component>.<knob>"`` keys; scalars kept as they are."""
    flat: dict[str, Any] = {}
    for component, values in loaded.items():
        if component == _PROVENANCE_KEY:
            continue  # metadata about the run, not a tunable component
        if isinstance(values, dict):
            for knob, value in values.items():
                flat[f"{component}.{knob}"] = value
        else:
            flat[component] = values
    return flat


class _Checkpoint:
    """An append-only JSON Lines record of one optimisation, readable by the next.

    Three kinds of line: a ``header`` per run, an ``evaluation`` per complete
    dataset pass (keyed so a later run can recognise the same measurement), and
    a ``trial`` per recorded trial. Lines are flushed as they are written, so
    an interrupted run loses nothing it had finished. A line that cannot be
    read back (a truncated final line after a crash) is skipped.
    """

    def __init__(self, path: Path, strategy: str, fingerprint: dict[str, str] | None = None):
        self.path = Path(path)
        self._evaluations: dict[str, dict[str, Any]] = {}
        self.resumable = 0
        #: Whether a stored evaluation was re-measured and reproduced in this run.
        self.verified = False
        #: The stored evaluation being re-measured: ``(key, report)``.
        self.pending: tuple[str | None, EvaluationReport] | None = None
        #: The stored evaluations this run took as they were.
        self.read_back: list[EvaluationReport] = []
        fingerprint = dict(fingerprint or {})
        if self.path.exists():
            text = self.path.read_text(encoding="utf-8")
            self.load_entries(text, fingerprint)
            if text and not text.endswith("\n"):
                # The last run died mid-line: close it so the next record does not join it.
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write("\n")
            self.resumable = len(self._evaluations)
            if self.resumable:
                logger.info(
                    "[%s] %s holds %d evaluation(s) from an earlier run; matching ones will "
                    "be reused",
                    strategy,
                    self.path,
                    self.resumable,
                )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        from adapt_agent import __version__

        self._append(
            {
                "type": "header",
                "schema_version": CONFIG_SCHEMA_VERSION,
                "adapt_agent_version": __version__,
                "strategy": strategy,
                "started_at": time.time(),
                "fingerprint": fingerprint,
            }
        )

    def load_entries(self, text: str, fingerprint: dict[str, str]) -> None:
        matched = False
        for line in text.splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            if record.get("type") == "header":
                matched = self.check_header(record.get("fingerprint"), fingerprint)
                continue
            if not matched or record.get("type") != "evaluation":
                continue
            key, report = record.get("key"), record.get("report")
            if isinstance(key, str) and isinstance(report, dict):
                self._evaluations[key] = report

    def check_header(self, written: Any, fingerprint: dict[str, str]) -> bool:
        if not isinstance(written, dict):
            return False
        differs = sorted(
            name
            for name in set(written) | set(fingerprint)
            if written.get(name) != fingerprint.get(name)
        )
        if differs:
            raise CheckpointMismatchError(
                f"{self.path} was written by an optimisation with a different "
                f"{' and '.join(n.replace('_', ' ') for n in differs)}, so nothing in "
                "it can be resumed here. Delete it or pass another checkpoint_path."
            )
        return True

    def _append(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=repr) + "\n")

    def verify(self, key: str | None, fresh: EvaluationReport) -> None:
        """Compare a fresh measurement with the stored one it stands in for.

        A checkpoint is only worth resuming if what it recorded is still true.
        Its fingerprint covers the dataset, the metrics and the search space,
        but nothing can fingerprint the agent's own code or the model behind
        it -- so one stored evaluation is measured again, and if the scores
        differ nothing else in the file is believed either.
        """
        pending = self.pending
        if pending is None or pending[0] != key:
            return
        self.pending = None
        stored = pending[1]
        if not fresh.is_complete:
            return  # nothing to compare yet; the next resumed evaluation is checked
        old, new = row_scores(stored), row_scores(fresh)
        same = (
            old is not None and new is not None and not rows_differ(old, new)
            if old is not None or new is not None
            else abs(stored.score - fresh.score) <= 1e-9
        )
        if not same:
            raise CheckpointMismatchError(
                f"{self.path} does not describe this agent any more: a configuration it "
                f"recorded at {stored.score:.4f} now scores {fresh.score:.4f} on the same rows. "
                "The agent, its model or the harness has changed since the file was written "
                "(or the agent is not deterministic), so none of its evaluations can be "
                "reused. Delete it or pass another checkpoint_path; checkpoint_tag= lets you "
                "version a checkpoint explicitly."
            )
        self.verified = True

    def write_trial(self, trial: Trial) -> None:
        self._append({"type": "trial", **trial.to_dict()})

    def write_evaluation(self, key: str | None, report: EvaluationReport) -> None:
        if key is None or key in self._evaluations:
            return
        data = report_to_data(report)
        self._evaluations[key] = data
        self._append({"type": "evaluation", "key": key, "report": data})

    def lookup(self, key: str | None) -> EvaluationReport | None:
        data = self._evaluations.get(key) if key is not None else None
        if data is None:
            return None
        try:
            return report_from_data(data)
        except Exception:  # an unreadable record is a miss, never a crash
            logger.debug("unreadable checkpoint record", exc_info=True)
            return None


def metric_signature(metric: Any) -> tuple[Any, ...]:
    return (
        getattr(metric, "name", type(metric).__name__),
        getattr(metric, "on_error", None),
        getattr(metric, "needs_example", False),
        getattr(metric, "structural", False),
        callable_signature(getattr(metric, "fn", metric)),
    )


def captured_setting(value: Any) -> Any:
    if isinstance(value, _MetricCache):
        return {}
    if isinstance(value, Metric):
        return metric_signature(value)
    if is_plain_data(value):
        return value
    return type(value).__qualname__


def callable_signature(fn: Any) -> str:
    """Hash the implementation and bound scoring options without persisting their values."""
    if fn is None:
        return "none"
    if isinstance(fn, str):
        return fn
    target = getattr(fn, "__func__", fn)
    name = (
        f"{getattr(target, '__module__', '')}.{getattr(target, '__qualname__', type(fn).__name__)}"
    )
    code = getattr(target, "__code__", None)
    if code is not None:
        settings = [target.__defaults__, target.__kwdefaults__]
        settings.extend(cell_value(cell) for cell in target.__closure__ or ())
        encoded = json.dumps(
            [code_identity(code), [captured_setting(v) for v in settings]], sort_keys=True
        )
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        return f"{name}#{digest}"
    return name


def cell_value(cell: Any) -> Any:
    try:
        return cell.cell_contents
    except ValueError:  # a closure variable not assigned yet
        return "<empty cell>"


def code_identity(code: types.CodeType) -> list[Any]:
    """The parts of a code object that decide what it computes.

    Deliberately not ``marshal.dumps(code)``: that also records the file name,
    the line numbers and which constants happen to be shared at that moment. The
    same metric then hashed differently after an edit elsewhere in its file, in
    a restarted notebook kernel, or once its module was loaded from ``.pyc``,
    and every one of those refused a resume as "a different harness".

    How the arguments bind is part of it: ``def score(output, *expected)``
    compiles to the same bytecode as ``(output, expected)`` but scores a tuple.
    """
    return [
        code.co_code.hex(),
        list(code.co_names),
        [constant_identity(c) for c in code.co_consts],
        [code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount],
        list(code.co_varnames[: bound_argument_count(code)]),
        code.co_flags & _CALLING_FLAGS,
    ]


#: Flags that change how a call binds its arguments or what it returns (``__future__`` ones do not).
_CALLING_FLAGS = (
    inspect.CO_VARARGS
    | inspect.CO_VARKEYWORDS
    | inspect.CO_GENERATOR
    | inspect.CO_COROUTINE
    | inspect.CO_ASYNC_GENERATOR
    | inspect.CO_ITERABLE_COROUTINE
)


def bound_argument_count(code: types.CodeType) -> int:
    """How many leading ``co_varnames`` are parameters, ``*args`` and ``**kwargs`` included."""
    count = code.co_argcount + code.co_kwonlyargcount
    count += bool(code.co_flags & inspect.CO_VARARGS)
    return count + bool(code.co_flags & inspect.CO_VARKEYWORDS)


def constant_identity(value: Any) -> Any:
    if isinstance(value, types.CodeType):
        return ["code", code_identity(value)]
    if isinstance(value, (frozenset, set)):
        # Iteration order follows string hashing, which is randomised per process.
        return ["set", sorted(json.dumps(constant_identity(v)) for v in value)]
    if isinstance(value, tuple):
        return ["tuple", [constant_identity(v) for v in value]]
    if isinstance(value, bytes):
        return ["bytes", value.hex()]
    return [type(value).__name__, repr(value)]


def harness_signature(harness: Any) -> str:
    """What about a harness changes the scores it produces, as a short hash.

    Metric names and their functions' code, the primary metric, the output
    extractor and how conversations are fed. Not the concurrency or the
    timeout, which change how long a pass takes rather than what it measures.
    """
    parts: list[str] = [str(getattr(harness, "primary_metric", ""))]
    for metric in getattr(harness, "metrics", None) or []:
        parts.append(repr(metric_signature(metric)))
    parts.append(f"extractor={callable_signature(getattr(harness, 'output_extractor', None))}")
    parts.append(f"conversation={callable_signature(getattr(harness, 'conversation_input', None))}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def report_to_data(report: EvaluationReport) -> dict[str, Any]:
    data = {f.name: getattr(report, f.name) for f in dataclasses.fields(report)}
    data["results"] = [
        {f.name: getattr(result, f.name) for f in dataclasses.fields(result)}
        for result in report.results
    ]
    return json.loads(json.dumps(data, ensure_ascii=False, default=repr))  # type: ignore[no-any-return]


def report_from_data(data: dict[str, Any]) -> EvaluationReport:
    result_fields = {f.name for f in dataclasses.fields(ExampleResult)}
    results = []
    for raw in data.get("results", []):
        kept = {k: v for k, v in raw.items() if k in result_fields}
        kept["transient_metrics"] = tuple(kept.get("transient_metrics") or ())
        kept["not_applicable"] = tuple(kept.get("not_applicable") or ())
        results.append(ExampleResult(**kept))
    report_fields = {f.name for f in dataclasses.fields(EvaluationReport)}
    kept = {k: v for k, v in data.items() if k in report_fields and k != "results"}
    return EvaluationReport(results=results, **kept)


__all__ = [
    "Trial",
    "OptimizationResult",
    "Optimizer",
    "GridSearchOptimizer",
    "RandomSearchOptimizer",
    "CoordinateAscentOptimizer",
    "BootstrapFewShotOptimizer",
    "EvolutionaryOptimizer",
    "PipelineOptimizer",
    "make_default_optimizer",
    "load_tuned_config",
    "TunedConfig",
    "CONFIG_SCHEMA_VERSION",
]
