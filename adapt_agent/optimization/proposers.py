"""Candidate proposers: how new parameter values are generated.

An optimizer never invents values itself; it asks *proposers* for candidate
values for a given :class:`~adapt_agent.optimization.parameters.Parameter`, then
evaluates each one. This keeps the optimizer's control flow (search, accept,
loop) separate from the strategy for generating ideas, and lets the
LLM-as-judge participate in *improvement* (not just scoring) by rewriting prompts
from observed failures.

Proposers fall into two camps:

* **Deterministic / offline** -- :class:`CandidateProposer`,
  :class:`NumericProposer`, :class:`PromptMutationProposer`,
  :class:`FewShotProposer`. No network, fully reproducible under a seed.
* **LLM-driven** -- :class:`LLMProposer` uses an
  :class:`~adapt_agent.optimization.judge.LLMJudge` to critique failures and
  rewrite an instruction. The judge wraps a user-supplied completion function,
  so even this path adds no hard dependency.

All proposers implement :meth:`Proposer.supports` and :meth:`Proposer.propose`.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from adapt_agent.optimization.dataset import GoldenDataset
from adapt_agent.optimization.parameters import Parameter, ParameterKind

if TYPE_CHECKING:  # avoid import cycles at runtime
    from adapt_agent.optimization.evaluation import EvaluationReport
    from adapt_agent.optimization.judge import LLMJudge
    from adapt_agent.optimization.target import OptimizableAgent


@dataclass
class ProposalContext:
    """Everything a proposer may need to generate candidates.

    Args:
        parameter: The parameter to propose new values for.
        agent: The optimization target (for component lookups).
        dataset: The dataset being optimized against (train split).
        report: The most recent evaluation report (baseline / current best),
            the source of failures used to drive improvement. May be ``None``.
        judge: An optional LLM judge for critique-driven proposals.
        rng: Seeded RNG for reproducible sampling/selection.
        n: Desired number of candidates (a hint, not a hard guarantee).
        recommendations: Shared sink for advisory, human-readable suggestions
            (e.g. new tools/skills to add). The optimizer passes one list in on
            every context and reads it back after the search; proposers that
            cannot return live values (such as :class:`LLMToolProposer`) append
            their ideas here instead.
        demo_rows: Filled in by proposers whose candidates are *copied from*
            dataset rows (:class:`FewShotProposer`): candidate value -> the
            ``dataset`` row indices it was built from. The optimizer scores such
            a candidate only on the other rows -- a demonstration answers the
            very row it was copied from, so scoring it there measures the copy.
        judge_meter: Set by the optimizer: ``callable(judge) -> judge`` that
            wraps a judge so that every call made through it is checked
            against the run's budgets first and has its tokens and cost
            counted towards ``max_tokens`` / ``max_cost`` and reported in
            ``OptimizationResult.usage`` (``proposer_*`` keys). A proposer
            that calls a judge should go through :meth:`metered`; the built-in
            ones do. ``None`` outside an optimizer run.
    """

    parameter: Parameter
    agent: OptimizableAgent
    dataset: GoldenDataset
    report: EvaluationReport | None = None
    judge: LLMJudge | None = None
    rng: random.Random = field(default_factory=random.Random)
    n: int = 4
    recommendations: list[str] = field(default_factory=list)
    demo_rows: dict[Any, tuple[int, ...]] = field(default_factory=dict)
    judge_meter: Callable[[Any], Any] | None = None

    def metered(self, judge: Any) -> Any:
        """``judge``, wrapped so the run's budgets see what it spends.

        Returns ``judge`` itself when there is none or no optimizer is
        metering this context. The wrapper forwards everything to the judge;
        a call made once a run budget is spent raises
        :class:`~adapt_agent.exceptions.BudgetExhaustedError` instead of
        reaching the model, which ends the search (let it propagate).
        """
        if judge is None or self.judge_meter is None:
            return judge
        return self.judge_meter(judge)


class Proposer:
    """Base class for candidate proposers."""

    name: str = "proposer"

    def supports(self, parameter: Parameter) -> bool:
        """Return ``True`` if this proposer can handle ``parameter``."""
        raise NotImplementedError

    def propose(self, ctx: ProposalContext) -> list[Any]:
        """Return candidate values for ``ctx.parameter`` (excluding the current)."""
        raise NotImplementedError


class CandidateProposer(Proposer):
    """Yields a parameter's explicit candidates (or a numeric grid)."""

    name = "candidates"

    def supports(self, parameter: Parameter) -> bool:
        return bool(parameter.candidates) or parameter.bounds is not None

    def propose(self, ctx: ProposalContext) -> list[Any]:
        current = ctx.parameter.read()
        options = ctx.parameter.enumerate_candidates()
        return [o for o in options if o != current]


class NumericProposer(Proposer):
    """Samples numeric values within bounds, plus local perturbations of current."""

    name = "numeric"

    def supports(self, parameter: Parameter) -> bool:
        return parameter.bounds is not None

    def propose(self, ctx: ProposalContext) -> list[Any]:
        param = ctx.parameter
        assert param.bounds is not None
        low, high = param.bounds
        current = param.read()
        out: list[Any] = []
        # Local perturbations around the current value (coordinate-ascent style).
        if isinstance(current, (int, float)):
            span = (high - low) or 1.0
            for delta in (-0.2, -0.1, 0.1, 0.2):
                cand = param._coerce_numeric(min(high, max(low, current + delta * span)))
                if cand != current and cand not in out:
                    out.append(cand)
        # Random exploration to escape local optima.
        while len(out) < ctx.n:
            cand = param.sample(ctx.rng)
            if cand != current and cand not in out:
                out.append(cand)
            else:
                break
        return out[: ctx.n]


#: Generic, task-agnostic instruction reinforcements appended to a base prompt.
_PROMPT_DIRECTIVES = (
    "Think step by step and reason carefully before giving your final answer.",
    "Be concise and precise. Do not include irrelevant information.",
    "Ground every claim in the provided context; if you are unsure, say so rather than guessing.",
    "Follow the requested output format exactly.",
    "Double-check your answer for correctness before responding.",
)


class PromptMutationProposer(Proposer):
    """Deterministic prompt variants by appending generic best-practice directives.

    A dependency-free baseline for prompt optimization: it never needs an LLM and
    is fully reproducible, yet often yields measurable gains. Pair it with
    :class:`LLMProposer` for failure-targeted rewrites.
    """

    name = "prompt_mutation"

    def __init__(self, directives: tuple[str, ...] = _PROMPT_DIRECTIVES):
        self.directives = directives

    def supports(self, parameter: Parameter) -> bool:
        return parameter.kind is ParameterKind.PROMPT

    def propose(self, ctx: ProposalContext) -> list[Any]:
        base = ctx.parameter.read()
        if not isinstance(base, str):
            return []
        base = base.rstrip()
        out: list[Any] = []
        for directive in self.directives:
            candidate = f"{base}\n\n{directive}" if base else directive
            if candidate != ctx.parameter.read():
                out.append(candidate)
        return out[: ctx.n]


class FewShotProposer(Proposer):
    """Bootstraps in-context example blocks from currently-correct dataset rows.

    For a :data:`~adapt_agent.optimization.parameters.ParameterKind.FEW_SHOT`
    parameter, it selects up to ``shots`` examples the agent already answers well
    (per the latest report) and formats them into a demonstration block. Several
    blocks are proposed using different example subsets.

    Each block's source rows are recorded in :attr:`ProposalContext.demo_rows`,
    and the optimizer scores the block only on the *other* rows -- so a block
    built from every row of a small dataset has nothing left to be measured
    on, and is never accepted.
    """

    name = "few_shot"

    def __init__(self, shots: int = 3, *, variants: int = 3):
        self.shots = shots
        self.variants = variants

    def supports(self, parameter: Parameter) -> bool:
        return parameter.kind is ParameterKind.FEW_SHOT

    def propose(self, ctx: ProposalContext) -> list[Any]:
        rows = self._labeled_rows(ctx)
        if not rows:
            return []
        out: list[Any] = []
        for _ in range(self.variants):
            if len(rows) <= self.shots:
                chosen = list(rows)
            else:
                chosen = ctx.rng.sample(rows, self.shots)
            block = self._format([(inputs, expected) for _, inputs, expected in chosen])
            if block and block not in out:
                out.append(block)
                ctx.demo_rows[block] = tuple(sorted(index for index, _, _ in chosen))
        return out

    def _labeled_pool(self, ctx: ProposalContext) -> list[tuple[Any, Any]]:
        """The ``(inputs, expected)`` pairs demonstrations are drawn from."""
        return [(inputs, expected) for _, inputs, expected in self._labeled_rows(ctx)]

    def _labeled_rows(self, ctx: ProposalContext) -> list[tuple[int, Any, Any]]:
        """Like :meth:`_labeled_pool`, with each pair's dataset row index."""
        # Prefer examples the agent currently gets right (high-quality demos).
        correct_inputs: set[int] = set()
        if ctx.report is not None:
            primary = ctx.report.primary_metric
            for r in ctx.report.results:
                if r.error is None and r.scores.get(primary, 0.0) >= 1.0:
                    correct_inputs.add(r.index)
        labeled = [
            (i, ex.inputs, ex.expected)
            for i, ex in enumerate(ctx.dataset)
            if ex.expected is not None
        ]
        pool = [row for row in labeled if not correct_inputs or row[0] in correct_inputs]
        # Fall back to all labeled rows if filtering left nothing.
        return pool or labeled

    @staticmethod
    def _format(pairs: list[tuple[Any, Any]]) -> str:
        lines = ["Here are some examples:"]
        for inp, exp in pairs:
            lines.append(f"\nInput: {inp}\nOutput: {exp}")
        return "\n".join(lines)


class LLMProposer(Proposer):
    """Rewrites prompts from judged failures using an LLM judge.

    For each proposal it collects the examples the current configuration still
    fails, asks the judge to critique a sample of them, then asks the judge to
    rewrite the instruction so those failures are avoided. This is the
    "LLM-as-judge improves the prompt" loop.

    Args:
        judge: The judge used for critique + rewrite. If ``None`` at propose
            time, falls back to the judge on the :class:`ProposalContext`.
        rewrites: How many rewritten variants to request.
        critique_samples: How many failures to critique per rewrite (bounded).
    """

    name = "llm"

    def __init__(
        self,
        judge: LLMJudge | None = None,
        *,
        rewrites: int = 2,
        critique_samples: int = 3,
    ):
        self.judge = judge
        self.rewrites = rewrites
        self.critique_samples = critique_samples

    def supports(self, parameter: Parameter) -> bool:
        return parameter.kind is ParameterKind.PROMPT

    def propose(self, ctx: ProposalContext) -> list[Any]:
        judge = ctx.metered(self.judge or ctx.judge)
        current = ctx.parameter.read()
        if judge is None or not isinstance(current, str) or not current:
            return []
        batches = self._failure_batches(ctx, judge)
        if not batches:
            return []
        criteria = self._criteria(ctx)
        out: list[Any] = []
        for failures in batches:
            rewritten = judge.improve_prompt(current, failures, criteria=criteria)
            if rewritten and rewritten not in out and rewritten != current:
                out.append(rewritten)
        return out

    def _failure_batches(self, ctx: ProposalContext, judge: LLMJudge) -> list[list[dict[str, Any]]]:
        """Up to ``rewrites`` *distinct* failure samples, one per rewrite request.

        Each rewrite is asked about a different sample of failures. Sending the
        same instruction and the same failures twice is the same request: a
        deterministic judge answers it identically, so the second call bought
        nothing. When the failure pool is too small to vary, one call is made.
        Critiques are requested once per failing row, however many samples
        include it.
        """
        if ctx.report is None:
            return []
        failing = ctx.report.failures()
        if not failing:
            return []
        size = min(len(failing), self.critique_samples)
        samples: list[list[Any]] = []
        keys: set[tuple[int, ...]] = set()
        # Bounded retries: with a pool barely larger than a sample, a fresh
        # draw often repeats an earlier one.
        for _ in range(max(1, self.rewrites) * 4):
            if len(samples) >= max(1, self.rewrites):
                break
            # Sample (seeded) across the whole failure pool rather than always
            # taking the first few, so later-failing examples are not ignored.
            sample = ctx.rng.sample(failing, size)
            key = tuple(sorted(id(r) for r in sample))
            if key in keys:
                if size == len(failing):
                    break  # only one distinct sample exists
                continue
            keys.add(key)
            samples.append(sample)
        critiques: dict[int, str] = {}
        return [self._records(sample, judge, critiques) for sample in samples]

    def _collect_failures(self, ctx: ProposalContext, judge: LLMJudge) -> list[dict[str, Any]]:
        """One sample of judged failures (the first rewrite's)."""
        batches = self._failure_batches(ctx, judge)
        return batches[0] if batches else []

    @staticmethod
    def _records(
        sample: list[Any], judge: LLMJudge, critiques: dict[int, str]
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for r in sample:
            critique = ""
            if r.error is None:
                if id(r) not in critiques:
                    critiques[id(r)] = judge.critique(r.inputs, r.output, r.expected)
                critique = critiques[id(r)]
            records.append(
                {
                    "input": r.inputs,
                    "output": r.output if r.error is None else f"<error: {r.error}>",
                    "expected": r.expected,
                    "critique": critique,
                }
            )
        return records

    @staticmethod
    def _criteria(ctx: ProposalContext) -> str | None:
        # Surface a shared criteria hint if every example agrees on one.
        criteria = {
            ex.metadata.get("criteria")
            for ex in ctx.dataset
            if isinstance(ex.metadata, dict) and ex.metadata.get("criteria")
        }
        return next(iter(criteria)) if len(criteria) == 1 else None


class ToolAblationProposer(Proposer):
    """Proposes drop-one tool/skill subsets for selection optimization.

    Tool/skill selection becomes a real search space when each candidate is the
    full set minus one member (ablation). This proposer simply surfaces the
    parameter's pre-computed candidate subsets (see
    :func:`adapt_agent.optimization.introspection.tool_subset_candidates`),
    excluding the current value, so the optimizer can evaluate each subset.
    """

    name = "tool_ablation"

    def supports(self, parameter: Parameter) -> bool:
        return parameter.kind in (ParameterKind.TOOL, ParameterKind.SKILL)

    def propose(self, ctx: ProposalContext) -> list[Any]:
        current = ctx.parameter.read()
        options = ctx.parameter.enumerate_candidates()
        # Candidate subsets are typically lists/tuples (unhashable), so compare
        # by equality rather than relying on set membership.
        return [o for o in options if o != current]


class LLMToolProposer(Proposer):
    """Advisory new-tool/skill suggestions via the LLM judge.

    Unlike :class:`ToolAblationProposer` (which searches over *existing* tools),
    this proposer asks the judge for *new* tools/skills that might help, based on
    observed failures. Since it cannot synthesize live callables, it never
    returns candidate values -- it records human-readable suggestions into
    :attr:`ProposalContext.recommendations` and returns ``[]``. This keeps tool
    *selection* (a real search) separate from new-tool *suggestion* (advisory).

    Args:
        judge: The judge used to suggest tools. If ``None`` at propose time,
            falls back to the judge on the :class:`ProposalContext`.
        max_failures: How many failure records to pass to the judge (bounded).
        n: How many tool suggestions to request.
    """

    name = "llm_tool"

    def __init__(
        self,
        judge: LLMJudge | None = None,
        *,
        max_failures: int = 5,
        n: int = 3,
    ):
        self.judge = judge
        self.max_failures = max_failures
        self.n = n

    def supports(self, parameter: Parameter) -> bool:
        return parameter.kind in (ParameterKind.TOOL, ParameterKind.SKILL)

    def propose(self, ctx: ProposalContext) -> list[Any]:
        judge = ctx.metered(self.judge or ctx.judge)
        if judge is None:
            return []
        component = ctx.parameter.component or ""
        current_tools = self._current_tool_names(ctx.parameter.read())
        failures = self._failure_records(ctx)
        suggestions = judge.suggest_tools(component, failures, current_tools, n=self.n)
        label = f"[{component}] " if component else ""
        for s in suggestions:
            if not isinstance(s, dict):
                continue
            name = s.get("name") or "(unnamed)"
            description = s.get("description") or ""
            rationale = s.get("rationale") or ""
            text = f"{label}consider tool: {name}"
            if description:
                text += f" -- {description}"
            if rationale:
                text += f" ({rationale})"
            if text not in ctx.recommendations:
                ctx.recommendations.append(text)
        # Advisory only: never synthesize live callables as candidate values.
        return []

    @staticmethod
    def _current_tool_names(current: Any) -> list[str]:
        if not current:
            return []
        if isinstance(current, (list, tuple, set)):
            return [LLMToolProposer._tool_name(t) for t in current]
        return [LLMToolProposer._tool_name(current)]

    @staticmethod
    def _tool_name(tool: Any) -> str:
        if isinstance(tool, str):
            return tool
        return getattr(tool, "name", None) or getattr(tool, "__name__", None) or str(tool)

    def _failure_records(self, ctx: ProposalContext) -> list[dict[str, Any]]:
        if ctx.report is None:
            return []
        failing = ctx.report.failures()
        if not failing:
            return []
        sample = failing[: self.max_failures]
        records: list[dict[str, Any]] = []
        for r in sample:
            records.append(
                {
                    "input": r.inputs,
                    "output": r.output if r.error is None else f"<error: {r.error}>",
                    "expected": r.expected,
                    "critique": "",
                }
            )
        return records


def default_proposers(judge: LLMJudge | None = None) -> list[Proposer]:
    """A sensible default proposer set covering every parameter kind.

    Includes the LLM proposer first (so prompt rewrites are tried ahead of
    generic mutations) only when a ``judge`` is available.
    """
    proposers: list[Proposer] = []
    if judge is not None:
        proposers.append(LLMProposer(judge))
    proposers.extend(
        [
            PromptMutationProposer(),
            FewShotProposer(),
            CandidateProposer(),
            NumericProposer(),
            ToolAblationProposer(),
        ]
    )
    if judge is not None:
        proposers.append(LLMToolProposer())
    return proposers


def proposers_for(parameter: Parameter, proposers: list[Proposer]) -> list[Proposer]:
    """Filter ``proposers`` to those that support ``parameter``."""
    return [p for p in proposers if p.supports(parameter)]


__all__ = [
    "ProposalContext",
    "Proposer",
    "CandidateProposer",
    "NumericProposer",
    "PromptMutationProposer",
    "FewShotProposer",
    "LLMProposer",
    "ToolAblationProposer",
    "LLMToolProposer",
    "default_proposers",
    "proposers_for",
]
