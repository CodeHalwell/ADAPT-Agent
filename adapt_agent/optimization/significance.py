"""Paired significance tests for "is this configuration really better?".

An optimizer compares an *incumbent* configuration with a *challenger* on the
same dataset rows. Comparing two means throws away the pairing and treats every
wobble as signal: an agent that is right 70% of the time, scored twice on ten
rows, differs by 0.2 between runs about a third of the time with no change at
all. The decision has to be made on the **per-row deltas** -- challenger minus
incumbent on the same row -- and has to ask whether they are larger than chance
would produce.

:func:`compare_rows` does that with an exact **sign-flip (paired permutation)
test**: under "the change does nothing", each row's delta is as likely to be
positive as negative, so the observed sum is compared with the sum under every
assignment of signs. It needs no SciPy and makes no distributional assumption,
which matters for 0/1 metrics where a t-test is a poor fit. Exact enumeration
is used whenever the number of distinct sums stays small (always, for 0/1 or
coarsely graded metrics); a seeded Monte Carlo or a normal approximation takes
over for long runs of continuous deltas, so a result is still reproducible.

Small datasets are reported as what they are. With ``n`` rows the smallest
achievable one-sided p-value is ``0.5 ** n`` -- even when every row improves --
so at ``alpha=0.05`` four rows can *never* be significant.
:attr:`PairedComparison.decidable` says when the test could not have reached a
verdict, rather than letting a perfect-looking sweep on four rows read as proof.

"Is it no worse than this much?" is a different question, and flipping signs
does not answer it: shifted by the margin, every unchanged pass/fail row would
count as a small piece of evidence, and a handful of rows on which nothing
happened would prove that nothing ever will. :func:`margin_p_value` asks
instead how likely the observed scores are from an agent that loses exactly
the margin, which takes far more rows (:func:`min_rows_for_margin`).
"""

from __future__ import annotations

import bisect
import math
import random
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from adapt_agent.optimization.evaluation import EvaluationReport

#: Distinct partial sums past which exact enumeration gives way (0/1 metrics have ``n + 1``).
_EXACT_SUM_LIMIT = 20_000
#: Changed rows from which the normal approximation replaces exact enumeration.
_NORMAL_APPROX_MIN_ROWS = 30
#: Monte Carlo draws when neither exact enumeration nor the normal approximation fits.
_MONTE_CARLO_DRAWS = 20_000
#: Changed rows up to which the best-of-family test enumerates every sign assignment.
_MAX_STAT_EXACT_ROWS = 12
#: Bounds on the best-of-family test's draws above that (draws x candidates x rows).
_MAX_STAT_MIN_DRAWS = 400
_MAX_STAT_MAX_DRAWS = 5_000
_MAX_STAT_WORK = 4_000_000
#: Bootstrap resamples for the reported interval.
_BOOTSTRAP_RESAMPLES = 2_000
#: Rows above which a normal interval replaces the bootstrap, to keep long runs cheap.
_BOOTSTRAP_MAX_ROWS = 400
#: Deltas closer to zero than this are treated as ties (floating-point noise).
_TIE = 1e-12
#: Scaling to whole numbers, so sums compare exactly: divisible by 1 to 15 (repeats) and by 100.
_SCALE = 3_603_600
#: Steps (sums x outcomes, over all rows) up to which the margin test is computed exactly.
_MARGIN_EXACT_WORK = 1_500_000
#: Sums less likely than this are dropped on the way.
_NEGLIGIBLE = 1e-12
#: Bounds on its simulated agents above that (agents x rows stays near the last figure).
_MARGIN_MIN_DRAWS = 2_000
_MARGIN_MAX_DRAWS = 20_000
_MARGIN_WORK = 2_000_000


def min_rows_for_significance(alpha: float) -> int:
    """The fewest paired rows for which *any* outcome can reach ``alpha``.

    With ``n`` rows the strongest possible evidence -- every row improves -- has
    a one-sided sign-flip p-value of ``0.5 ** n``. Fewer rows than this cannot
    show significance whatever happens on them.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return max(1, math.ceil(math.log(alpha) / math.log(0.5) - 1e-9))


def min_rows_for_margin(alpha: float, margin: float) -> int:
    """The fewest paired rows that can show a loss to be smaller than ``margin``.

    An agent that turns one right answer in fifty wrong loses 0.02, and shows no
    loss at all on ``n`` rows with probability ``0.98 ** n``. Until that falls to
    ``alpha``, rows on which nothing got worse do not rule such an agent out:
    149 rows for a margin of 0.02 at ``alpha=0.05``, 59 for 0.05, 29 for 0.1.
    Never fewer than :func:`min_rows_for_significance`.
    """
    if margin <= 0.0:
        raise ValueError(f"margin must be above 0, got {margin!r}")
    fewest = min_rows_for_significance(alpha)
    if margin >= 1.0:  # a score cannot fall by more than 1
        return fewest
    return max(fewest, math.ceil(math.log(alpha) / math.log1p(-margin) - 1e-9))


def smallest_margin(n_rows: int, alpha: float) -> float | None:
    """The smallest margin that ``n_rows`` rows with no loss could show to hold.

    :func:`min_rows_for_margin` the other way round: about ``3 / n_rows`` at
    ``alpha=0.05``. ``None`` when so few rows can show nothing.
    """
    if n_rows < min_rows_for_significance(alpha):
        return None
    return -math.expm1(math.log(alpha) / n_rows)


def min_detectable_effect(n_rows: int, alpha: float) -> float | None:
    """The smallest mean gain a pass/fail metric could ever show as significant.

    The most favourable outcome for a given gain is "some rows improve, none
    regress", and with ``k`` such rows the one-sided p-value is ``0.5 ** k``.
    Reaching ``alpha`` therefore needs ``k = min_rows_for_significance(alpha)``
    improved rows, i.e. a mean gain of at least ``k / n_rows`` -- with any
    regression at all it needs more. This is a floor on what the check can
    confirm, not a power calculation: a true gain *equal* to it is confirmed
    only about half the time.

    Returns ``None`` when ``n_rows`` is too small for any outcome to be
    significant. For a graded (non 0/1) metric the figure is in units of
    "rows that fully flip", so read it as an upper bound on sensitivity.
    """
    needed = min_rows_for_significance(alpha)
    if n_rows < needed:
        return None
    return needed / n_rows


@dataclass(frozen=True)
class PairedComparison:
    """The outcome of a paired comparison between two configurations.

    Args:
        delta: Mean per-row delta, challenger minus incumbent, over
            :attr:`n_rows`. Equal to the difference of the two means when both
            were scored on the same rows.
        p_value: One-sided p-value for "the challenger is better" under the
            sign-flip null hypothesis (``1.0`` when no row changed). With a
            margin and rows enough to show it, for "the challenger is worse by
            less than the margin" (:func:`margin_p_value`).
        n_rows: Rows compared: scored in both measurements and not excluded
            (e.g. a few-shot block's own demonstration rows).
        n_better: Rows where the challenger scored higher.
        n_worse: Rows where the challenger scored lower.
        alpha: Significance level the verdict uses.
        min_effect: Minimum mean delta required on top of significance.
            Negative for a non-inferiority test (``compare_rows(margin=)``):
            minus the margin.
        repeats: Measurements per configuration that were averaged per row.
        ci_low: Lower end of a two-sided ``1 - 2 * alpha`` interval for
            :attr:`delta`, when one was computed (bootstrap, or a normal
            interval on long runs) -- a 90% interval at ``alpha=0.05``. That
            width is the one consistent with the **one-sided** test at
            ``alpha``: its lower end is a one-sided ``1 - alpha`` lower bound,
            so a significant gain has ``ci_low`` above zero (up to the
            difference between a bootstrap and an exact test). For reporting;
            the verdict uses the test.
        ci_high: Upper end of that interval.
    """

    delta: float
    p_value: float
    n_rows: int
    n_better: int
    n_worse: int
    alpha: float
    min_effect: float = 0.0
    repeats: int = 1
    ci_low: float | None = None
    ci_high: float | None = None

    @property
    def min_rows(self) -> int:
        """Rows needed before any outcome could be significant at :attr:`alpha`.

        With a margin, before an unchanged score could be (:func:`min_rows_for_margin`).
        """
        if self.min_effect < 0:
            return min_rows_for_margin(self.alpha, -self.min_effect)
        return min_rows_for_significance(self.alpha)

    @property
    def n_changed(self) -> int:
        """Rows whose score differs between the two configurations (non-ties).

        Only these carry evidence: the test conditions on them, so a
        comparison is significant only if at least :attr:`min_rows` rows
        changed, however many were compared.
        """
        return self.n_better + self.n_worse

    @property
    def confidence(self) -> float:
        """Coverage of the ``[ci_low, ci_high]`` interval (``1 - 2 * alpha``)."""
        return max(0.0, 1.0 - 2.0 * self.alpha)

    @property
    def min_detectable_effect(self) -> float | None:
        """See :func:`min_detectable_effect`, for this comparison's rows."""
        return min_detectable_effect(self.n_rows, self.alpha)

    @property
    def decidable(self) -> bool:
        """Whether this many rows could have shown significance at all.

        Counts every compared row, ties included, on purpose. A comparison
        that is *not* decidable may be accepted on its point estimate
        (``allow_small_sample``); counting only the rows that changed would
        extend that leniency to "three of thirty rows moved", which is a real
        absence of evidence rather than a dataset too small to hold any. See
        :attr:`n_changed` for the rows that actually carry the test.

        Too few rows to show a margin can still show a gain, which settles it.
        """
        settled = self.min_effect < 0 and self.p_value <= self.alpha
        return settled or self.n_rows >= self.min_rows

    @property
    def significant(self) -> bool:
        """The gain is larger than chance would produce, and large enough to matter."""
        return self.decidable and self.p_value <= self.alpha and self.delta > self.min_effect

    def describe(self) -> str:
        """A one-line, human-readable account of the comparison."""
        interval = ""
        if self.ci_low is not None and self.ci_high is not None:
            interval = f", {self.confidence:.0%} CI [{self.ci_low:+.4f}, {self.ci_high:+.4f}]"
        text = (
            f"delta {self.delta:+.4f} over {self.n_rows} row(s) "
            f"({self.n_better} better, {self.n_worse} worse{interval}), "
            f"p={self.p_value:.4f} at alpha={self.alpha:g}"
        )
        if self.min_effect < 0 and self.n_rows >= self.min_rows:
            text += f", against a loss of {-self.min_effect:g} or more"
        if self.repeats > 1:
            text += f", {self.repeats} repeats per configuration"
        if not self.decidable and self.min_effect < 0:
            text += (
                f"; {self.n_rows} row(s) cannot show a loss to be smaller than "
                f"{-self.min_effect:g} (at least {self.min_rows} needed)"
            )
        elif not self.decidable:
            text += (
                f"; {self.n_rows} row(s) cannot reach significance "
                f"(even if every row improved, p={0.5 ** self.n_rows:.4f}; "
                f"at least {self.min_rows} needed)"
            )
        elif self.n_changed < self.min_rows and self.delta > 0 and self.min_effect >= 0:
            text += (
                f"; only {self.n_changed} row(s) changed, and at least {self.min_rows} must "
                "improve for a gain to be significant"
            )
        return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "delta": self.delta,
            "p_value": self.p_value,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_rows": self.n_rows,
            "n_better": self.n_better,
            "n_worse": self.n_worse,
            "n_changed": self.n_changed,
            "confidence": self.confidence,
            "min_detectable_effect": self.min_detectable_effect,
            "repeats": self.repeats,
            "alpha": self.alpha,
            "min_effect": self.min_effect,
            "decidable": self.decidable,
            "significant": self.significant,
        }


def row_scores(report: EvaluationReport | None) -> list[float | None] | None:
    """Per-row primary-metric scores, indexed by dataset row.

    A row whose primary score was lost to a transient provider failure is
    ``None``: it carries a placeholder zero, not a measurement. Returns ``None``
    when the report does not hold a record for every evaluated row (the harness
    stores at most ``max_results``, and hand-built reports may hold none), so a
    paired test is never run on a silently truncated sample.
    """
    if report is None:
        return None
    n_rows = report.n_evaluated
    if n_rows <= 0 or len(report.results) < n_rows:
        return None
    primary = report.primary_metric
    scores: list[float | None] = [None] * n_rows
    seen = 0
    for result in report.results:
        if not 0 <= result.index < n_rows:
            return None
        seen += 1
        if result.transient or primary in result.transient_metrics:
            continue
        if primary in getattr(result, "not_applicable", ()):
            continue  # no reference to compare with, so the row pairs with nothing
        scores[result.index] = float(result.scores.get(primary, 0.0))
    return scores if seen == n_rows else None


def mean_rows(measurements: Sequence[Sequence[float | None]]) -> list[float | None]:
    """Average repeated measurements of one configuration row by row.

    A row is ``None`` only when no repeat scored it.
    """
    if not measurements:
        return []
    width = len(measurements[0])
    out: list[float | None] = []
    for i in range(width):
        values = [m[i] for m in measurements if i < len(m) and m[i] is not None]
        out.append(sum(values) / len(values) if values else None)  # type: ignore[arg-type]
    return out


def rows_differ(first: Sequence[float | None], second: Sequence[float | None]) -> bool:
    """Whether two measurements of one configuration disagree on any scored row."""
    return any(
        a is not None and b is not None and abs(a - b) > _TIE
        for a, b in zip(first, second, strict=False)
    )


def compare_rows(
    incumbent: Sequence[float | None],
    challenger: Sequence[float | None],
    *,
    alpha: float = 0.05,
    min_effect: float = 0.0,
    exclude: Iterable[int] = (),
    repeats: int = 1,
    interval: bool = False,
    seed: int | None = 0,
    margin: float = 0.0,
) -> PairedComparison:
    """Paired comparison of two per-row measurements over the same rows.

    Only rows scored in both measurements, and not in ``exclude``, are compared
    -- so a row throttled in one measurement drops out of *both*, and the two
    sides are always means over the same rows.

    Args:
        incumbent: Per-row scores of the current best configuration.
        challenger: Per-row scores of the candidate.
        alpha: Significance level.
        min_effect: Mean delta that must be exceeded as well.
        exclude: Row indices to leave out (e.g. rows a candidate was built from).
        repeats: Recorded on the result; the scores are already averaged.
        interval: Also compute a two-sided ``1 - 2 * alpha`` interval for the
            mean delta (a seeded bootstrap; normal on long runs), matching the
            one-sided test. Costs more than
            the test, so the search leaves it off and the final verdict asks.
        seed: Seed for any resampling, so a result is reproducible.
        margin: Test for non-inferiority instead: that the challenger is worse
            by less than ``margin`` on average, rather than better
            (:func:`margin_p_value`). Scores must lie between 0 and 1, as every
            :class:`~adapt_agent.optimization.metrics.Metric`'s do. On fewer
            rows than :func:`min_rows_for_margin` nothing can show that, and
            the test is the plain one: a challenger that is better is not
            worse. ``min_effect`` is then ``-margin``, and
            :attr:`PairedComparison.delta` is still the plain mean delta.
    """
    excluded = set(exclude)
    deltas = [
        c - i
        for index, (i, c) in enumerate(zip(incumbent, challenger, strict=False))
        if index not in excluded and i is not None and c is not None
    ]
    n = len(deltas)
    delta = sum(deltas) / n if n else 0.0
    ci_low = ci_high = None
    if interval and n:
        ci_low, ci_high = bootstrap_interval(deltas, alpha, seed)
    if margin and n >= min_rows_for_margin(alpha, margin):
        p_value = margin_p_value(deltas, margin, seed=seed)
    else:
        p_value = sign_flip_p_value(deltas, seed=seed)
    return PairedComparison(
        delta=delta,
        p_value=p_value,
        n_rows=n,
        n_better=sum(1 for d in deltas if d > _TIE),
        n_worse=sum(1 for d in deltas if d < -_TIE),
        alpha=alpha,
        min_effect=-margin if margin else min_effect,
        repeats=repeats,
        ci_low=ci_low,
        ci_high=ci_high,
    )


def sign_flip_p_value(deltas: Sequence[float], *, seed: int | None = 0) -> float:
    """One-sided p-value that the mean of ``deltas`` exceeds zero.

    Under the null hypothesis each row's delta is symmetric about zero, so
    every assignment of signs to the observed magnitudes is equally likely. The
    p-value is the share of those assignments whose sum is at least the one
    observed. Ties (zero deltas) contribute nothing either way.
    """
    magnitudes = [abs(d) for d in deltas if abs(d) > _TIE]
    if not magnitudes:
        return 1.0
    signed = [round(d * _SCALE) for d in deltas if abs(d) > _TIE]
    scaled = [abs(s) for s in signed]
    observed = sum(signed)

    exact = exact_tail(scaled, observed)
    if exact is not None:
        return exact
    if len(magnitudes) >= _NORMAL_APPROX_MIN_ROWS:
        spread = math.sqrt(sum(m * m for m in magnitudes))
        z = (observed / _SCALE) / spread if spread else 0.0
        return 1.0 - NormalDist().cdf(z)
    rng = random.Random(seed)
    hits = 0
    for _ in range(_MONTE_CARLO_DRAWS):
        total = sum(m if rng.random() < 0.5 else -m for m in scaled)
        if total >= observed:
            hits += 1
    return (hits + 1) / (_MONTE_CARLO_DRAWS + 1)


def margin_p_value(deltas: Sequence[float], margin: float, *, seed: int | None = 0) -> float:
    """One-sided p-value that the mean of ``deltas`` is above ``-margin``.

    The chance that an agent whose mean loss is exactly ``margin`` would do at
    least as well on this many rows as this one did. Of all such agents it
    takes the one most like the data: each delta that was seen keeps its place
    and is reweighted, no more than it must be, until the mean is ``-margin``;
    where that is not enough, the rest is a row lost whole (a delta of -1),
    which these rows may simply not have shown.

    For pass/fail rows this is the exact probability at the restricted
    maximum-likelihood estimate, the estimated p-value of Lloyd and Moldovan
    (2008) for Tango's (1998) problem; for graded ones, its empirical-likelihood
    counterpart. Over a grid of margins, row counts and rates of gain it wrongly
    passed a pass/fail agent that loses the margin at most 4.9% of the time at
    ``alpha=0.05``. When nothing was lost or gained on ``n`` rows it is
    ``(1 - margin) ** n``.

    Rows are taken to be independent, and scores to lie between 0 and 1: the
    worst a row can do is what the test turns on, so a delta outside [-1, 1]
    raises ``ValueError``. Exact for pass/fail and coarsely graded scores, a
    seeded simulation beyond.
    """
    n = len(deltas)
    units = [round(d * _SCALE) for d in deltas]
    if units and max(max(units), -min(units)) > _SCALE:
        raise ValueError("a margin can only be tested on scores between 0 and 1")
    observed = sum(units)
    if not n or observed <= -margin * _SCALE * n + 1:
        return 1.0
    if margin >= 1.0:
        return 0.0  # no agent loses more than 1, and this one lost less
    null = nearest_losing(units, margin)
    exact = repeated_tail(null, n, observed)
    if exact is not None:
        return exact
    draws = max(_MARGIN_MIN_DRAWS, min(_MARGIN_MAX_DRAWS, _MARGIN_WORK // n))
    rng = random.Random(seed)
    outcomes, weights = list(null), list(null.values())
    hits = sum(sum(rng.choices(outcomes, weights, k=n)) >= observed for _ in range(draws))
    return (hits + 1) / (draws + 1)


def nearest_losing(units: Sequence[int], margin: float) -> dict[int, float]:
    """The distribution nearest to these deltas whose mean is ``-margin``.

    ``units`` are deltas times :data:`_SCALE`, with a mean above that. Each is
    weighted by ``1 / (1 + pull * (delta + margin))``, the empirical-likelihood
    tilt; what the largest pull allowed still leaves over is a delta of -1.
    """
    n = len(units)
    counts = Counter(units)
    above = {unit: unit / _SCALE + margin for unit in counts}

    def slope(pull: float) -> float:
        return sum(count * above[u] / (1.0 + pull * above[u]) for u, count in counts.items())

    low, high = 0.0, 1.0 / (1.0 - margin)
    whole_loss_seen = min(counts) <= -_SCALE
    if whole_loss_seen or slope(high) < 0:
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (middle, high) if slope(middle) >= 0 else (low, middle)
    else:
        low = high
    fit = {u: count / (n * (1.0 + low * above[u])) for u, count in counts.items()}
    fit[-_SCALE] = fit.get(-_SCALE, 0.0) + max(0.0, 1.0 - sum(fit.values()))
    return fit


def repeated_tail(outcomes: Mapping[int, float], n: int, observed: int) -> float | None:
    """``P(sum of n independent draws >= observed)``, or ``None`` past the work limit."""
    distribution: dict[int, float] = {0: 1.0}
    work = 0
    for _ in range(n):
        work += len(distribution) * len(outcomes)
        if work > _MARGIN_EXACT_WORK:
            return None
        grown: dict[int, float] = {}
        for total, mass in distribution.items():
            for outcome, weight in outcomes.items():
                grown[total + outcome] = grown.get(total + outcome, 0.0) + mass * weight
        distribution = {total: mass for total, mass in grown.items() if mass > _NEGLIGIBLE}
    return min(1.0, sum(mass for total, mass in distribution.items() if total >= observed))


def selection_adjusted_p_value(
    best: Sequence[float],
    family: Sequence[Sequence[float]],
    *,
    seed: int | None = 0,
) -> float:
    """One-sided p-value for the *best of several* candidates on the same rows.

    ``best`` holds the winner's per-row deltas against the baseline and
    ``family`` those of every candidate the search compared on those rows (the
    winner included or not; it is added). Testing the winner alone ignores that
    it was picked for scoring highest on exactly these rows. Here the null
    distribution is that of the **largest studentised gain** across the
    family: each row's sign is flipped for all candidates together -- which
    keeps the correlation between candidates that share most of a
    configuration -- and the p-value is the share of sign assignments under
    which some candidate does at least as well as the winner did
    (Westfall-Young "max-T"). With one candidate it is the plain sign-flip
    test; it is never smaller than that.

    Each candidate's statistic is ``sum(d) / sqrt(sum(d ** 2))``: its total
    gain in units of its own noise. The denominator does not change when
    signs are flipped, so the test stays exact, and it puts every candidate
    on one scale. Comparing raw sums instead lets a rival that merely
    *changes many rows* -- thirty flips in both directions, no gain -- swing
    further under the null than a clean winner that fixes twelve rows and
    breaks none, and so mask it: with fifty such rivals on sixty rows the raw
    version discarded that winner 96% of the time, worse than dividing the
    level by fifty.

    A candidate that is clearly *worse* than the baseline is left out of the
    family (the recentring of Hansen's test for superior predictive ability:
    mean delta below ``-se * sqrt(2 ln ln n)``). Flipping its signs would turn
    a large real loss into a large imaginary gain, and one bad candidate would
    then hide every real improvement found beside it.

    Exact for up to 12 changed rows, a seeded Monte Carlo estimate above.
    """
    observed_sum = sum(best)
    best_norm = math.sqrt(sum(d * d for d in best))
    if observed_sum <= _TIE or best_norm <= _TIE:
        return 1.0
    observed = observed_sum / best_norm
    threshold = observed - 1e-9
    columns = changed_columns(rivals(best, family, threshold), len(best))
    if not columns:
        return 1.0
    width = len(columns[0])
    count = assignment_count(width, len(columns))
    hits = 0
    for signs in sign_assignments(width, count, seed):
        if reaches(signs, columns, threshold):
            hits += 1
    return tail_share(hits, count, exact=is_exact(width))


def selection_adjusted_min_detectable_effect(
    family: Sequence[Sequence[float]],
    n_rows: int,
    alpha: float,
    *,
    seed: int | None = 0,
) -> float | None:
    """The smallest gain the *selection-adjusted* check could have confirmed.

    :func:`min_detectable_effect` is the floor for one candidate chosen in
    advance: ``k`` rows improve, none regress, ``0.5 ** k <= alpha``. A winner
    picked as the best of several is tested against the largest studentised
    gain across the whole family (:func:`selection_adjusted_p_value`), and
    that asks for more. The most favourable winner -- ``k`` rows improved,
    none broken -- has the statistic ``sqrt(k)``, and its adjusted p-value is
    at least the share of sign assignments under which *some candidate in
    ``family``* reaches ``sqrt(k)``. This returns ``k / n_rows`` for the
    smallest ``k`` at which that share is at most ``alpha`` (and
    ``0.5 ** k <= alpha`` too).

    ``family`` holds the per-row deltas against the baseline of every
    candidate the search compared, each of length ``n_rows``. Like the plain
    figure this is a floor, not a power calculation: a gain below it could not
    have been confirmed on these rows beside these candidates, whichever rows
    it fell on; a gain equal to it is confirmed only some of the time. It is
    never below :func:`min_detectable_effect`, and equals it for a family
    that never changes a row. Candidates clearly worse than the baseline are
    left out, as the test leaves them out.

    Returns ``None`` when no gain on ``n_rows`` rows could have been confirmed
    at all. Exact for up to 12 changed rows, a seeded Monte Carlo estimate
    above (the same rule as the test).
    """
    needed = min_rows_for_significance(alpha)
    if n_rows < needed:
        return None
    plausible = [
        unit(vector, norm)
        for vector, norm in distinct_with_norms(family, n_rows)
        if not clearly_worse(vector)
    ]
    columns = changed_columns(plausible, n_rows)
    if not columns:
        return needed / n_rows
    width = len(columns[0])
    count = assignment_count(width, len(columns))
    maxima = sorted(largest_gain(signs, columns) for signs in sign_assignments(width, count, seed))
    exact = is_exact(width)
    for k in range(needed, n_rows + 1):
        hits = len(maxima) - bisect.bisect_left(maxima, math.sqrt(k) - 1e-9)
        if tail_share(hits, len(maxima), exact=exact) <= alpha:
            return k / n_rows
    return None


def distinct_with_norms(
    candidates: Iterable[Sequence[float]], n_rows: int
) -> Iterator[tuple[tuple[float, ...], float]]:
    """Each distinct candidate of length ``n_rows`` that changes some row, with its norm."""
    seen: set[tuple[float, ...]] = set()
    for candidate in candidates:
        vector = tuple(candidate)
        if len(vector) != n_rows or vector in seen:
            continue
        seen.add(vector)
        norm = math.sqrt(sum(d * d for d in vector))
        if norm > _TIE:
            yield vector, norm


def unit(vector: Sequence[float], norm: float) -> tuple[float, ...]:
    """``vector`` scaled to unit norm: its deltas in units of its own noise."""
    return tuple(d / norm for d in vector)


def rivals(
    best: Sequence[float], family: Iterable[Sequence[float]], threshold: float
) -> list[tuple[float, ...]]:
    """The winner, then every candidate that could match its statistic under some signs.

    A candidate that cannot reach ``threshold`` even with every changed row
    counted in its favour can never be the maximum, so it is left out. The
    winner itself always comes first and is never left out as clearly worse.
    """
    used: list[tuple[float, ...]] = []
    for position, (vector, norm) in enumerate(distinct_with_norms([best, *family], len(best))):
        if sum(abs(d) for d in vector) / norm < threshold:
            continue
        if position and clearly_worse(vector):
            continue
        used.append(unit(vector, norm))
    return used


def changed_columns(vectors: Sequence[Sequence[float]], n_rows: int) -> list[list[float]]:
    """Each vector restricted to the rows some vector changes (empty when none does)."""
    rows = [i for i in range(n_rows) if any(abs(v[i]) > _TIE for v in vectors)]
    if not rows:
        return []
    return [[v[i] for i in rows] for v in vectors]


def is_exact(width: int) -> bool:
    """Whether the best-of-family test enumerates every sign assignment to ``width`` rows."""
    return width <= _MAX_STAT_EXACT_ROWS


def assignment_count(width: int, n_columns: int) -> int:
    """How many sign assignments the best-of-family null distribution is built from."""
    if is_exact(width):
        every: int = 2**width
        return every
    work = max(1, width * n_columns)
    return max(_MAX_STAT_MIN_DRAWS, min(_MAX_STAT_MAX_DRAWS, _MAX_STAT_WORK // work))


def sign_assignments(width: int, count: int, seed: int | None) -> Iterator[list[float]]:
    """Every sign assignment to ``width`` rows when that is exact, else ``count`` seeded draws."""
    if is_exact(width):
        for pattern in range(2**width):
            yield [1.0 if pattern >> bit & 1 else -1.0 for bit in range(width)]
        return
    rng = random.Random(seed)
    for _ in range(count):
        yield [1.0 if rng.random() < 0.5 else -1.0 for _ in range(width)]


def reaches(signs: Sequence[float], columns: Sequence[Sequence[float]], threshold: float) -> bool:
    """Whether some candidate's signed statistic reaches ``threshold``."""
    for column in columns:
        if sum(s * d for s, d in zip(signs, column, strict=True)) >= threshold:
            return True
    return False


def largest_gain(signs: Sequence[float], columns: Sequence[Sequence[float]]) -> float:
    """The largest signed statistic across the candidates."""
    return max(sum(s * d for s, d in zip(signs, column, strict=True)) for column in columns)


def tail_share(hits: int, count: int, *, exact: bool) -> float:
    """The share of assignments that reached the observed statistic (Monte Carlo: add-one)."""
    return hits / count if exact else (hits + 1) / (count + 1)


def clearly_worse(deltas: Sequence[float]) -> bool:
    """Whether a candidate's mean delta is far enough below zero to leave the family."""
    n = len(deltas)
    if n < 3:
        return False
    mean = sum(deltas) / n
    if mean >= 0:
        return False
    variance = sum((d - mean) ** 2 for d in deltas) / (n - 1)
    standard_error = math.sqrt(variance / n)
    return mean < -standard_error * math.sqrt(2 * math.log(math.log(n)))


def exact_tail(scaled: Sequence[int], observed: int) -> float | None:
    """Exact ``P(sum >= observed)`` over all sign assignments, or ``None``.

    Builds the distribution of signed sums one row at a time. Returns ``None``
    when the number of distinct sums would grow past :data:`_EXACT_SUM_LIMIT`
    (long runs of distinct continuous deltas), leaving the caller to
    approximate.
    """
    distribution: dict[int, int] = {0: 1}
    for magnitude in scaled:
        grown: dict[int, int] = {}
        for total, count in distribution.items():
            grown[total + magnitude] = grown.get(total + magnitude, 0) + count
            grown[total - magnitude] = grown.get(total - magnitude, 0) + count
        if len(grown) > _EXACT_SUM_LIMIT:
            return None
        distribution = grown
    tail = sum(count for total, count in distribution.items() if total >= observed)
    # Integer over integer divides exactly; a float denominator overflowed from 1,024 rows.
    denominator: int = 2 ** len(scaled)
    return tail / denominator


def bootstrap_interval(
    deltas: Sequence[float], alpha: float, seed: int | None
) -> tuple[float, float]:
    """Two-sided ``1 - 2 * alpha`` interval for the mean delta.

    Each tail holds ``alpha``, so the lower end is the one-sided ``1 - alpha``
    lower bound that corresponds to the one-sided test the verdict uses. (A
    two-sided ``1 - alpha`` interval, reported before, put ``alpha / 2`` in
    each tail and so routinely included zero for a gain the test called
    significant.)
    """
    n = len(deltas)
    mean = sum(deltas) / n
    if n == 1:
        return mean, mean
    tail = min(alpha, 0.5)
    if n > _BOOTSTRAP_MAX_ROWS:
        variance = sum((d - mean) ** 2 for d in deltas) / (n - 1)
        half = NormalDist().inv_cdf(1 - tail) * math.sqrt(variance / n)
        return mean - half, mean + half
    rng = random.Random(seed)
    means = sorted(
        sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(_BOOTSTRAP_RESAMPLES)
    )
    low = means[int(math.floor(tail * (_BOOTSTRAP_RESAMPLES - 1)))]
    high = means[int(math.ceil((1 - tail) * (_BOOTSTRAP_RESAMPLES - 1)))]
    return low, high


__all__ = [
    "PairedComparison",
    "compare_rows",
    "margin_p_value",
    "mean_rows",
    "min_detectable_effect",
    "min_rows_for_margin",
    "min_rows_for_significance",
    "row_scores",
    "rows_differ",
    "selection_adjusted_min_detectable_effect",
    "selection_adjusted_p_value",
    "sign_flip_p_value",
    "smallest_margin",
]
