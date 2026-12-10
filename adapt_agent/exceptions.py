"""Exception hierarchy for ADAPT-Agent.

All exceptions raised intentionally by ADAPT-Agent derive from :class:`AdaptError`,
so callers can catch the whole family with a single ``except AdaptError``.
"""


class AdaptError(Exception):
    """Base class for all ADAPT-Agent errors."""


class SecurityBlockedError(AdaptError):
    """Raised when a security control blocks an agent input or output.

    Attributes:
        reason: Human-readable reason the content was blocked.
        threats: List of threat identifiers that triggered the block.
    """

    def __init__(self, reason: str, threats: "list[str] | None" = None):
        self.reason = reason
        self.threats = threats or []
        super().__init__(reason)


class SkillError(AdaptError):
    """Raised for problems installing or reading a bundled agent skill."""


class AdapterError(AdaptError):
    """Base class for framework-adapter errors."""


class MissingDependencyError(AdapterError):
    """Raised when an optional framework dependency is required but not installed."""

    def __init__(self, package: str, extra: str):
        self.package = package
        self.extra = extra
        super().__init__(
            f"The '{package}' package is required for this adapter. "
            f"Install it with: pip install adapt-agent[{extra}]"
        )


__all__ = [
    "AdaptError",
    "SecurityBlockedError",
    "SkillError",
    "AdapterError",
    "MissingDependencyError",
    "IncompleteEvaluationError",
    "NoTunableParametersError",
    "ParameterWriteError",
    "ConfigApplyError",
    "FatalEvaluationError",
    "BudgetExhaustedError",
    "CheckpointMismatchError",
]


class IncompleteEvaluationError(AdaptError):
    """An evaluation could not score every row, and the caller needs all of them.

    Raised when an optimizer's *baseline* stays incomplete after a re-run.
    Every candidate is compared against the baseline, so a score computed over
    a subset of the dataset makes the whole search meaningless -- and it fails
    quietly: the inflated baseline is unbeatable, so the run ends reporting the
    starting configuration, which is indistinguishable from "nothing improved".
    Better to stop and say so.
    """


class NoTunableParametersError(AdaptError, ValueError):
    """An optimizer was given an agent with nothing it could vary.

    Raised before any evaluation is spent. A run over an empty search space
    used to measure the baseline, try nothing, and report "no improving
    configuration found" -- indistinguishable from a search that looked and
    found nothing. Declare ``parameters=`` / ``components=`` (or check that
    introspection found the knobs you expected with
    ``OptimizableAgent.describe()``).
    """


class ParameterWriteError(AdaptError):
    """A parameter's setter raised, or a write did not take effect.

    Attributes:
        parameter: Name of the parameter (or a comma-separated list, when a
            restore failed on several).
    """

    def __init__(self, message: str, *, parameter: str = ""):
        self.parameter = parameter
        super().__init__(message)


class ConfigApplyError(AdaptError, ValueError):
    """A configuration could not be applied as given.

    Raised by a strict :meth:`OptimizableAgent.apply` before anything is
    written, naming every problem at once.

    Attributes:
        unknown: Keys that name no parameter of this agent.
        read_only: Keys naming a parameter that cannot be written.
        out_of_bounds: ``{name: value}`` for values outside the declared bounds,
            or outside the candidates of a closed-choice parameter (a model,
            hyperparameter or routing knob with candidates and no bounds).
        problems: Every other problem, as human-readable lines (e.g. a stale
            ``_provenance`` fingerprint).
    """

    def __init__(
        self,
        message: str,
        *,
        unknown: "list[str] | None" = None,
        read_only: "list[str] | None" = None,
        out_of_bounds: "dict[str, object] | None" = None,
        problems: "list[str] | None" = None,
    ):
        self.unknown = list(unknown or [])
        self.read_only = list(read_only or [])
        self.out_of_bounds = dict(out_of_bounds or {})
        self.problems = list(problems or [])
        super().__init__(message)


class FatalEvaluationError(AdaptError):
    """A metric cannot grade *anything* as configured, so the run was stopped.

    A judge with a missing SDK or a rejected API key fails every row the same
    way. Scoring each of those rows ``on_error`` produced a complete-looking
    report of zeros; the harness now stops at the first such failure instead.
    The original error is the ``__cause__``.

    Attributes:
        metric: Name of the metric that failed.
    """

    def __init__(self, message: str, *, metric: str = ""):
        self.metric = metric
        super().__init__(message)


class BudgetExhaustedError(AdaptError):
    """A run-level budget ran out before the baseline could be measured.

    Budgets that run out *during* the search stop it gracefully (the result
    says so in ``budget_exhausted``); this is raised only when there is not
    even a baseline to report.
    """


class CheckpointMismatchError(AdaptError, ValueError):
    """A ``checkpoint_path`` file belongs to a different optimisation.

    The file was written against other rows, other metrics or another search
    space, so nothing in it could be resumed. Raised before anything is
    evaluated rather than appending a second, unrelated run to the same file.
    Delete the file, or give this run its own path.
    """
