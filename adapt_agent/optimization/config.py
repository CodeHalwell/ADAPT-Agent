"""Declarative YAML/JSON training configuration for agent optimization.

This module turns a single config file into a fully wired optimization run, so a
user can "train" their agent system -- tune prompts, few-shot blocks, models,
hyperparameters, routing knobs, and **tool/skill allow-lists** -- and harden it
against unwanted behaviour, without writing glue code.

A config file describes five things:

* ``target`` -- how to run the system (an entrypoint ``module:attribute``) and,
  optionally, the named ``components`` (sub-agents) to introspect for tunable knobs.
* ``dataset`` -- the golden data (path + format + optional column overrides).
* ``judge`` -- the provider-agnostic LLM-as-judge, used both to score outputs and,
  when ``adversarial: true``, to act as a harsh critic/adversary that drives prompt
  rewrites and proposes new tools/skills.
* ``metrics`` / ``primary_metric`` -- how runs are scored.
* ``optimizer`` -- the search strategy and budget.
* ``parameters`` -- optional explicit knobs the framework does not expose
  (routing thresholds, magentic round limits, a model candidate pool, ...). Each
  binds to a live attribute on a resolved component via ``attr`` / ``attr_path``.

Validation is friendly and **fail-soft where it should be**: a temperature bound
that exceeds the provider's allowable range is clamped with a warning rather than
crashing the run; unknown metric/provider/optimizer names raise a clear
:class:`TrainingConfigError`.

Example (YAML)::

    target:
      entrypoint: "myapp.app:run"          # callable input -> output
      components:                          # introspected for tunable knobs
        manager:    "myapp.agents:manager"
        researcher: "myapp.agents:researcher"
    dataset:
      path: "golden.jsonl"
      format: jsonl
    judge:
      provider: anthropic
      model: claude-opus-5-5
      adversarial: true                    # the judge IS the adversary
    metrics: [exact_match, token_f1]
    optimizer:
      type: default
      max_evals: 60
      suggest_tools: true                  # let the judge propose new tools/skills
      max_agent_calls: 5000                # run limits (all optional): stop the
      max_seconds: 1800                    # search and keep the best so far
      timeout: 120                         # seconds allowed for one agent call
      checkpoint_path: trials.jsonl        # trial log; resumes a rerun
    parameters:
      - name: workflow.max_round_count
        kind: routing
        component: workflow
        attr: max_round_count
        bounds: [4, 12]
        step: 1
      - name: manager.temperature
        kind: hyperparam
        component: manager
        attr_path: chat_client.temperature
        bounds: [0.0, 1.5]                 # clamped to the provider max if needed

Trust boundary: **a training config is code.** ``target`` entries are
``module:attribute`` references that are imported -- running the module's
top-level code -- and a trailing ``()`` calls the object; the current working
directory is importable. Only load configs you would run as a script. The
``judge`` section forwards a fixed set of keys (:data:`JUDGE_KEYS`) and refuses
anything else, so a config cannot point the judge at another endpoint
(``base_url``) or carry an ``api_key``; set credentials in the environment.

Then::

    from adapt_agent.optimization.config import run_training
    result = run_training("train.yaml")
    print(result)                 # baseline vs best, applied in place
    for tip in result.recommendations:
        print(tip)                # judge-proposed new tools/skills, etc.
"""

from __future__ import annotations

import dataclasses
import difflib
import importlib
import json
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from adapt_agent.optimization import providers as _providers
from adapt_agent.optimization.dataset import GoldenDataset
from adapt_agent.optimization.evals import _choose_extractor
from adapt_agent.optimization.evaluation import EvaluationHarness
from adapt_agent.optimization.introspection import detect
from adapt_agent.optimization.metrics import (
    Metric,
    _resolve_check,
    available_metric_names,
    get_metric,
    metric_factory,
)
from adapt_agent.optimization.optimizers import (
    BootstrapFewShotOptimizer,
    CoordinateAscentOptimizer,
    EvolutionaryOptimizer,
    GridSearchOptimizer,
    OptimizationResult,
    Optimizer,
    RandomSearchOptimizer,
    make_default_optimizer,
)
from adapt_agent.optimization.parameters import Parameter, ParameterKind
from adapt_agent.optimization.target import OptimizableAgent, wrap

logger = logging.getLogger(__name__)

#: Hard ceiling for any sampling temperature when the provider's max is unknown.
_DEFAULT_MAX_TEMPERATURE = 2.0

#: The Claude model used in examples and when an ``anthropic`` judge names none.
#: Owned by :mod:`adapt_agent.optimization.providers`; the literal is only the
#: fallback for a build that does not define the constant.
DEFAULT_ANTHROPIC_MODEL: str = getattr(_providers, "DEFAULT_ANTHROPIC_MODEL", "claude-opus-5-5")

#: Keys a ``judge:`` section may carry. Everything else is refused: unknown keys
#: used to be forwarded to the provider constructor, so a config could set
#: ``base_url`` (sending every graded output to another host) or embed an
#: ``api_key`` in a file that gets committed.
JUDGE_KEYS = frozenset(
    {
        # JudgeSpec fields
        "provider",
        "model",
        "adversarial",
        "scale",
        "pass_threshold",
        "score_is_normalized",
        "criteria",
        "metric_name",
        # LLMJudge options
        "rubric",
        "max_failures",
        "on_error",
        # provider sampling options
        "temperature",
        "max_tokens",
        "timeout",
        # retry budget: total seconds one judge call may spend across retries
        "retry_deadline",
        # reliability and cost: grade N times and average; reuse verdicts kept
        # in a file; stay under the provider's rate limit
        "samples",
        "cache",
        "requests_per_minute",
        "tokens_per_minute",
        # accepted for backwards compatibility and ignored with a warning: the
        # judge sends its own system prompt (the rubric) on every call
        "system",
    }
)

#: Keys each other section may carry. An unknown key is refused with a
#: did-you-mean, because a silently ignored typo (``max_eval: 500``) runs the
#: whole optimisation on a default the author never chose.
_TOP_LEVEL_KEYS = frozenset(
    {"target", "dataset", "judge", "metrics", "primary_metric", "optimizer", "parameters"}
)
_TARGET_KEYS = frozenset({"entrypoint", "runner", "components", "name"})
_DATASET_KEYS = frozenset({"path", "format", "input_key", "expected_key", "val_path"})
_OPTIMIZER_KEYS = frozenset(
    {
        "type",
        "max_evals",
        "min_improvement",
        "seed",
        "kinds",
        "suggest_tools",
        "verbose",
        "alpha",
        "repeats",
        "holdout_fraction",
        "allow_small_sample",
        "detect_nondeterminism",
        "max_agent_calls",
        "max_seconds",
        "max_tokens",
        "max_cost",
        "timeout",
        "checkpoint_path",
        "checkpoint_tag",
        # how the final verdict is reached, and guardrails a candidate must keep
        "verify",
        "cv_folds",
        "constraints",
    }
)
_PARAMETER_KEYS = frozenset(
    {
        "name",
        "kind",
        "component",
        "attr",
        "attr_path",
        "bounds",
        "candidates",
        "step",
        "max_temperature",
    }
)

_OPTIMIZER_TYPES: dict[str, Any] = {
    "default": "default",  # special-cased -> make_default_optimizer
    "coordinate_ascent": CoordinateAscentOptimizer,
    "grid": GridSearchOptimizer,
    "random": RandomSearchOptimizer,
    "evolutionary": EvolutionaryOptimizer,
    "bootstrap_few_shot": BootstrapFewShotOptimizer,
}


class TrainingConfigError(ValueError):
    """Raised when a training configuration is invalid or cannot be wired up."""


# --------------------------------------------------------------------------- #
# Config dataclasses                                                          #
# --------------------------------------------------------------------------- #


@dataclass
class ParameterSpec:
    """A single explicit tunable knob declared in the config.

    Binds to ``getattr(component, attr)`` (or a dotted ``attr_path``) on a resolved
    component object, so the optimizer can read and write it in place.
    """

    name: str
    kind: str
    component: str | None = None
    attr: str | None = None
    attr_path: str | None = None
    bounds: tuple[float, float] | None = None
    candidates: list[Any] | None = None
    step: float | None = None
    max_temperature: float | None = None


@dataclass
class TargetSpec:
    entrypoint: str | None = None
    runner: str | None = None
    components: dict[str, str] = field(default_factory=dict)
    name: str = "agent"


@dataclass
class DatasetSpec:
    path: str
    format: str | None = None
    input_key: str | None = None
    expected_key: str | None = None
    val_path: str | None = None


@dataclass
class JudgeSpec:
    provider: str
    model: str | None = None
    adversarial: bool = False
    scale: int = 10
    pass_threshold: float = 0.6
    score_is_normalized: bool = False
    criteria: str | None = None
    metric_name: str = "quality"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizerSpec:
    type: str = "default"
    max_evals: int = 60
    min_improvement: float | None = None
    seed: int | None = 0
    kinds: list[str] | None = None
    suggest_tools: bool = True
    verbose: bool = False
    #: Acceptance settings for the paired significance test. ``None`` keeps the
    #: optimizer's own default.
    alpha: float | None = None
    repeats: int | None = None
    holdout_fraction: float | None = None
    allow_small_sample: bool | None = None
    detect_nondeterminism: bool | None = None
    #: Run limits. ``None`` means no limit. ``timeout`` is the per-row limit on
    #: one agent call (seconds); the others bound the whole run.
    max_agent_calls: int | None = None
    max_seconds: float | None = None
    max_tokens: int | None = None
    #: A spend limit in the currency of ``set_model_prices`` (agent, judge and
    #: proposers). Usage with no price attached is not limited by it.
    max_cost: float | None = None
    timeout: float | None = None
    checkpoint_path: str | None = None
    #: A label a checkpoint file must carry to be resumed (see ``Optimizer``).
    checkpoint_tag: str | None = None
    #: ``"holdout"`` or ``"cv"``; ``None`` keeps the optimizer's default.
    verify: str | None = None
    cv_folds: int | None = None
    #: ``{measure: (op, limit)}`` or ``(op, limit, "absolute")``, as ``Optimizer`` takes it.
    constraints: dict[str, Any] | None = None

    def verification_kwargs(self) -> dict[str, Any]:
        """The verdict and guardrail settings that were set, as optimizer keyword arguments."""
        values = {
            "verify": self.verify,
            "cv_folds": self.cv_folds,
            "constraints": self.constraints,
            "checkpoint_tag": self.checkpoint_tag,
        }
        return {name: value for name, value in values.items() if value is not None}

    def limit_kwargs(self) -> dict[str, Any]:
        """The run limits that were set, as optimizer keyword arguments."""
        values = {
            "max_agent_calls": self.max_agent_calls,
            "max_seconds": self.max_seconds,
            "max_tokens": self.max_tokens,
            "max_cost": self.max_cost,
            "checkpoint_path": self.checkpoint_path,
        }
        return {name: value for name, value in values.items() if value is not None}

    def acceptance_kwargs(self) -> dict[str, Any]:
        """The significance settings that were set, as optimizer keyword arguments."""
        values = {
            "alpha": self.alpha,
            "repeats": self.repeats,
            "holdout_fraction": self.holdout_fraction,
            "allow_small_sample": self.allow_small_sample,
            "detect_nondeterminism": self.detect_nondeterminism,
        }
        return {name: value for name, value in values.items() if value is not None}


@dataclass
class TrainingConfig:
    """A fully-parsed training configuration (see module docstring)."""

    target: TargetSpec
    dataset: DatasetSpec
    judge: JudgeSpec | None = None
    #: Metric names, or ``{"name": ..., **options}`` mappings (e.g.
    #: ``{"name": "field_match", "field": "lane"}``; ``"as"`` renames it).
    metrics: list[Any] = field(default_factory=lambda: ["exact_match"])
    primary_metric: str | None = None
    optimizer: OptimizerSpec = field(default_factory=OptimizerSpec)
    parameters: list[ParameterSpec] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Loading & parsing                                                           #
# --------------------------------------------------------------------------- #


def load_training_config(path: str | Path) -> TrainingConfig:
    """Parse a YAML (or JSON) training config file into a :class:`TrainingConfig`.

    Raises:
        TrainingConfigError: if the file is missing, unparseable, or invalid.
    """
    p = Path(path)
    if not p.exists():
        raise TrainingConfigError(f"Config file not found: {p}")
    raw = _load_mapping(p)
    config = parse_training_config(raw)
    base = p.resolve().parent
    config.dataset.path = _resolve_data_path(config.dataset.path, base)
    if config.dataset.val_path:
        config.dataset.val_path = _resolve_data_path(config.dataset.val_path, base)
    return config


def _resolve_data_path(path: str, base: Path) -> str:
    """Resolve a dataset path against the config file's directory.

    A relative path is looked up next to the config file first, so a config
    works from any working directory; if nothing is there it is left as
    written and resolves against the current directory, as it always did.
    """
    candidate = Path(path)
    if candidate.is_absolute():
        return path
    beside_config = base / candidate
    if beside_config.exists():
        return str(beside_config)
    return path


def _reject_unknown_keys(section: str, raw: dict[str, Any], allowed: frozenset[str]) -> None:
    """Refuse keys ``section`` does not define, suggesting the nearest valid one."""
    unknown = [str(k) for k in raw if str(k) not in allowed]
    if not unknown:
        return
    parts = []
    for key in sorted(unknown):
        close = difflib.get_close_matches(key, sorted(allowed), n=1, cutoff=0.6)
        parts.append(f"{key!r} (did you mean {close[0]!r}?)" if close else repr(key))
    where = f"{section}: " if section else ""
    raise TrainingConfigError(
        f"{where}unknown key(s) {', '.join(parts)}. Allowed: {sorted(allowed)}"
    )


def _number(section: str, raw: dict[str, Any], key: str, kind: type, default: Any) -> Any:
    """``section.key`` as ``kind`` (``int`` or ``float``); absent/null -> ``default``."""
    value = raw.get(key)
    if value is None:
        return default
    label = f"{section}.{key}"
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TrainingConfigError(f"{label} must be a number, got {value!r}")
    try:
        number = float(value)
    except ValueError as exc:
        raise TrainingConfigError(f"{label} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise TrainingConfigError(f"{label} must be a finite number, got {value!r}")
    if kind is int:
        if number != int(number):
            raise TrainingConfigError(f"{label} must be a whole number, got {value!r}")
        return int(number)
    return number


def _require(condition: bool, label: str, rule: str, value: Any) -> None:
    if not condition:
        raise TrainingConfigError(f"{label} must be {rule}, got {value!r}")


def _strict_bool(section: str, raw: dict[str, Any], key: str, default: bool) -> bool:
    """``section.key`` as a real boolean. ``bool("false")`` is ``True``, so a
    quoted ``adversarial: "false"`` used to switch the adversary *on*."""
    value = raw.get(key)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise TrainingConfigError(f"{section}.{key} must be true or false, got {value!r}")
    return value


def _optional_str(section: str, raw: dict[str, Any], key: str) -> str | None:
    value = raw.get(key)
    if value is not None and not isinstance(value, str):
        raise TrainingConfigError(f"{section}.{key} must be a string, got {value!r}")
    return value


def _load_mapping(p: Path) -> dict[str, Any]:
    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - pyyaml is a core dep
            raise TrainingConfigError(
                "PyYAML is required to read YAML configs. Install adapt-agent "
                "(which depends on pyyaml) or use a .json config."
            ) from exc
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise TrainingConfigError(f"Invalid YAML in {p}: {exc}") from exc
    elif suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise TrainingConfigError(f"Invalid JSON in {p}: {exc}") from exc
    else:
        # Best effort: try YAML (it is a superset of JSON).
        try:
            import yaml

            data = yaml.safe_load(text)
        except Exception as exc:  # noqa: BLE001
            raise TrainingConfigError(
                f"Unknown config format for {p!r} (use .yaml/.yml/.json): {exc}"
            ) from exc
    if not isinstance(data, dict):
        raise TrainingConfigError(f"Config root must be a mapping, got {type(data).__name__}")
    return data


def parse_training_config(raw: dict[str, Any]) -> TrainingConfig:
    """Validate and structure a raw config mapping."""
    if not isinstance(raw, dict):
        raise TrainingConfigError(f"Config root must be a mapping, got {type(raw).__name__}")
    # Keys starting with ``x-`` or ``_`` are free for notes and YAML anchors.
    _reject_unknown_keys(
        "",
        {k: v for k, v in raw.items() if not str(k).startswith(("x-", "_"))},
        _TOP_LEVEL_KEYS,
    )
    target_raw = raw.get("target")
    if not isinstance(target_raw, dict):
        raise TrainingConfigError("Config must contain a 'target' mapping")
    _reject_unknown_keys("target", target_raw, _TARGET_KEYS)
    components_raw = target_raw.get("components") or {}
    if not isinstance(components_raw, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in components_raw.items()
    ):
        raise TrainingConfigError(
            "target.components must map component names to 'module:attribute' strings"
        )
    target = TargetSpec(
        entrypoint=_optional_str("target", target_raw, "entrypoint"),
        runner=_optional_str("target", target_raw, "runner"),
        components=dict(components_raw),
        name=_optional_str("target", target_raw, "name") or "agent",
    )
    if not target.entrypoint and not target.runner and not target.components:
        raise TrainingConfigError(
            "target needs at least an 'entrypoint', a 'runner', or 'components'"
        )

    ds_raw = raw.get("dataset")
    if not isinstance(ds_raw, dict) or not ds_raw.get("path"):
        raise TrainingConfigError("Config must contain a 'dataset' mapping with a 'path'")
    _reject_unknown_keys("dataset", ds_raw, _DATASET_KEYS)
    if not isinstance(ds_raw["path"], str):
        raise TrainingConfigError(f"dataset.path must be a string, got {ds_raw['path']!r}")
    dataset = DatasetSpec(
        path=ds_raw["path"],
        format=_optional_str("dataset", ds_raw, "format"),
        input_key=_optional_str("dataset", ds_raw, "input_key"),
        expected_key=_optional_str("dataset", ds_raw, "expected_key"),
        val_path=_optional_str("dataset", ds_raw, "val_path"),
    )

    judge = None
    judge_raw = raw.get("judge")
    if isinstance(judge_raw, str):
        # Shorthand: ``judge: anthropic`` is ``judge: {provider: anthropic}``.
        # It used to be ignored without a word, leaving the run unjudged.
        judge_raw = {"provider": judge_raw}
    elif judge_raw is not None and not isinstance(judge_raw, dict):
        raise TrainingConfigError(
            f"'judge' must be a provider name or a mapping, got {type(judge_raw).__name__}"
        )
    if isinstance(judge_raw, dict):
        if not judge_raw.get("provider") or not isinstance(judge_raw["provider"], str):
            raise TrainingConfigError("judge requires a 'provider' name")
        unknown = sorted(str(k) for k in judge_raw if k not in JUDGE_KEYS)
        if unknown:
            hints = []
            for key in unknown:
                close = difflib.get_close_matches(key, sorted(JUDGE_KEYS), n=1, cutoff=0.6)
                if close:
                    hints.append(f"{key!r}: did you mean {close[0]!r}?")
            hint = f" ({'; '.join(hints)})" if hints else ""
            raise TrainingConfigError(
                f"judge: unsupported key(s) {unknown}{hint}. Allowed: {sorted(JUDGE_KEYS)}. "
                "Endpoints and credentials (base_url, api_key, ...) cannot be set from a "
                "config file: put the key in the provider's environment variable, or build "
                "the judge in code and pass it to the harness."
            )
        known = {
            "provider",
            "model",
            "adversarial",
            "scale",
            "pass_threshold",
            "score_is_normalized",
            "criteria",
            "metric_name",
        }
        extra = {k: v for k, v in judge_raw.items() if k not in known}
        if "system" in extra:
            # The judge sends its own system prompt (the grading rubric) on
            # every call, so a provider-level one never reached the model.
            extra.pop("system")
            logger.warning(
                "judge.system has no effect and is ignored: the judge sends its rubric as "
                "the system prompt. Use judge.rubric or judge.criteria instead."
            )
        for key, low in (("temperature", 0.0), ("max_tokens", 1), ("max_failures", 0)):
            if extra.get(key) is not None:
                kind = float if key == "temperature" else int
                extra[key] = _number("judge", extra, key, kind, None)
                _require(extra[key] >= low, f"judge.{key}", f">= {low}", extra[key])
        for key in ("timeout", "retry_deadline"):
            if extra.get(key) is not None:
                extra[key] = _number("judge", extra, key, float, None)
                _require(extra[key] > 0, f"judge.{key}", "a positive number of seconds", extra[key])
        if extra.get("samples") is not None:
            extra["samples"] = _number("judge", extra, "samples", int, None)
            _require(
                extra["samples"] >= 1, "judge.samples", "a whole number >= 1", extra["samples"]
            )
        for key in ("requests_per_minute", "tokens_per_minute"):
            if extra.get(key) is not None:
                extra[key] = _number("judge", extra, key, float, None)
                _require(extra[key] > 0, f"judge.{key}", "greater than 0", extra[key])
        cache = extra.get("cache")
        if cache is not None and not isinstance(cache, (bool, str)):
            raise TrainingConfigError(
                f"judge.cache must be true (in memory) or a file path, got {cache!r}"
            )
        if extra.get("on_error") is not None:
            # The score recorded for a failed grading call. `on_error: skip`
            # used to reach the judge as a string and fail on the first row.
            extra["on_error"] = _number("judge", extra, "on_error", float, None)
            _require(
                0.0 <= extra["on_error"] <= 1.0, "judge.on_error", "in [0, 1]", extra["on_error"]
            )
        if extra.get("rubric") is not None and not isinstance(extra["rubric"], str):
            raise TrainingConfigError(f"judge.rubric must be a string, got {extra['rubric']!r}")
        scale = _number("judge", judge_raw, "scale", int, 10)
        _require(scale >= 1, "judge.scale", "a whole number >= 1", scale)
        pass_threshold = _number("judge", judge_raw, "pass_threshold", float, 0.6)
        _require(0.0 <= pass_threshold <= 1.0, "judge.pass_threshold", "in [0, 1]", pass_threshold)
        judge = JudgeSpec(
            provider=judge_raw["provider"],
            model=_optional_str("judge", judge_raw, "model"),
            adversarial=_strict_bool("judge", judge_raw, "adversarial", False),
            scale=scale,
            pass_threshold=pass_threshold,
            score_is_normalized=_strict_bool("judge", judge_raw, "score_is_normalized", False),
            criteria=_optional_str("judge", judge_raw, "criteria"),
            metric_name=_optional_str("judge", judge_raw, "metric_name") or "quality",
            extra=extra,
        )

    metrics = raw.get("metrics")
    if metrics is None or metrics == []:
        # With a judge and no metrics the judge is the metric. Adding
        # ``exact_match`` by default scored every judged run against a
        # reference the dataset often does not have.
        metrics = [] if judge is not None else ["exact_match"]
    if isinstance(metrics, str):
        metrics = [metrics]
    if not isinstance(metrics, list):
        raise TrainingConfigError("'metrics' must be a list of metric names")
    for m in metrics:
        _validate_metric_spec(m)

    opt_raw = raw.get("optimizer") or {}
    if not isinstance(opt_raw, dict):
        raise TrainingConfigError("'optimizer' must be a mapping")
    _reject_unknown_keys("optimizer", opt_raw, _OPTIMIZER_KEYS)
    opt_type = str(opt_raw.get("type", "default")).lower()
    if opt_type not in _OPTIMIZER_TYPES:
        raise TrainingConfigError(
            f"Unknown optimizer type {opt_type!r}. Available: {sorted(_OPTIMIZER_TYPES)}"
        )
    # An explicit ``seed: null`` means "unseeded"; an absent key means 0.
    seed = _number("optimizer", opt_raw, "seed", int, None) if "seed" in opt_raw else 0
    max_evals = _number("optimizer", opt_raw, "max_evals", int, 60)
    _require(max_evals >= 1, "optimizer.max_evals", "a whole number >= 1", max_evals)
    kinds_raw = opt_raw.get("kinds")
    if isinstance(kinds_raw, str):
        kinds_raw = [kinds_raw]
    if kinds_raw is not None and not isinstance(kinds_raw, list):
        raise TrainingConfigError(f"optimizer.kinds must be a list, got {kinds_raw!r}")
    optimizer = OptimizerSpec(
        type=opt_type,
        max_evals=max_evals,
        min_improvement=_number("optimizer", opt_raw, "min_improvement", float, None),
        seed=seed,
        kinds=list(kinds_raw) if kinds_raw else None,
        suggest_tools=_optional_bool(opt_raw, "suggest_tools") is not False,
        verbose=bool(_optional_bool(opt_raw, "verbose")),
        alpha=_optional_number(opt_raw, "alpha", float),
        repeats=_optional_number(opt_raw, "repeats", int),
        holdout_fraction=_optional_number(opt_raw, "holdout_fraction", float),
        allow_small_sample=_optional_bool(opt_raw, "allow_small_sample"),
        detect_nondeterminism=_optional_bool(opt_raw, "detect_nondeterminism"),
        max_agent_calls=_positive_limit(opt_raw, "max_agent_calls", int),
        max_seconds=_positive_limit(opt_raw, "max_seconds", float),
        max_tokens=_positive_limit(opt_raw, "max_tokens", int),
        max_cost=_positive_limit(opt_raw, "max_cost", float),
        timeout=_positive_limit(opt_raw, "timeout", float),
        checkpoint_path=_checkpoint_path(opt_raw),
        checkpoint_tag=_checkpoint_tag(opt_raw),
        verify=_verify_mode(opt_raw),
        cv_folds=_optional_number(opt_raw, "cv_folds", int),
        constraints=parse_constraint_specs(opt_raw.get("constraints")),
    )
    if optimizer.cv_folds is not None:
        _require(optimizer.cv_folds >= 2, "optimizer.cv_folds", ">= 2", optimizer.cv_folds)
    if optimizer.kinds:
        for k in optimizer.kinds:
            _coerce_kind(k)  # validates
    if optimizer.alpha is not None:
        _require(0.0 < optimizer.alpha < 1.0, "optimizer.alpha", "in (0, 1)", optimizer.alpha)
    if optimizer.repeats is not None:
        _require(optimizer.repeats >= 1, "optimizer.repeats", ">= 1", optimizer.repeats)
    if optimizer.holdout_fraction is not None:
        _require(
            0.0 <= optimizer.holdout_fraction < 1.0,
            "optimizer.holdout_fraction",
            "in [0, 1)",
            optimizer.holdout_fraction,
        )
    if optimizer.min_improvement is not None:
        _require(
            optimizer.min_improvement >= 0.0,
            "optimizer.min_improvement",
            ">= 0",
            optimizer.min_improvement,
        )

    parameters_raw = raw.get("parameters") or []
    if not isinstance(parameters_raw, list):
        raise TrainingConfigError("'parameters' must be a list of parameter mappings")
    parameters = [_parse_parameter_spec(p) for p in parameters_raw]
    primary_metric = raw.get("primary_metric")
    if primary_metric is not None and not isinstance(primary_metric, str):
        raise TrainingConfigError(f"primary_metric must be a metric name, got {primary_metric!r}")

    config = TrainingConfig(
        target=target,
        dataset=dataset,
        judge=judge,
        metrics=metrics,
        primary_metric=primary_metric,
        optimizer=optimizer,
        parameters=parameters,
    )
    validate_training_config(config)
    return config


def validate_training_config(config: TrainingConfig) -> None:
    """Every check that needs no import of user code, no file and no network.

    Run by :func:`parse_training_config`, so ``--check`` reports these instead
    of a run discovering them after the judge client is built or -- worse --
    part-way through a search. Each is re-checked where the object is built,
    for configs assembled in code.
    """
    for label, path in (("path", config.dataset.path), ("val_path", config.dataset.val_path)):
        if path:
            _dataset_format(path, config.dataset.format, f"dataset.{label}")

    if config.judge is not None:
        _check_judge_provider(config.judge)

    names = [_metric_name(spec) for spec in config.metrics]
    if config.judge is not None:
        names.append(config.judge.metric_name)
    if not names:
        raise TrainingConfigError("no metrics configured: list 'metrics' or add a 'judge'")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise TrainingConfigError(
            f"metric name(s) {duplicates} are configured more than once; rename one with 'as' "
            "(or judge.metric_name)"
        )
    if config.primary_metric is not None and config.primary_metric not in names:
        close = difflib.get_close_matches(config.primary_metric, names, n=1, cutoff=0.6)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        raise TrainingConfigError(
            f"primary_metric {config.primary_metric!r} is not among configured metrics "
            f"{names}{hint}"
        )

    if config.optimizer.type == "default":
        _pipeline_acceptance_kwargs(config.optimizer)

    for spec in config.parameters:
        _check_parameter_spec(spec, config.target.components)


_DATASET_FORMATS = ("jsonl", "ndjson", "json", "csv")


def _dataset_format(path: str, fmt: str | None, label: str = "dataset") -> str:
    resolved = (fmt or Path(path).suffix.lstrip(".")).lower()
    if resolved not in _DATASET_FORMATS:
        source = "dataset.format" if fmt else f"the extension of {label}"
        raise TrainingConfigError(
            f"Unknown dataset format {resolved!r} (from {source}); use jsonl/json/csv, or set "
            "dataset.format"
        )
    return resolved


def _check_judge_provider(spec: JudgeSpec) -> None:
    from adapt_agent.optimization.judges import JUDGE_REGISTRY

    provider = spec.provider.lower()
    known = sorted({*JUDGE_REGISTRY, *_providers.available_providers()})
    if provider not in known:
        close = difflib.get_close_matches(provider, known, n=1, cutoff=0.6)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        raise TrainingConfigError(
            f"Unknown judge provider {spec.provider!r}{hint}. Available: {known}"
        )


def _metric_name(spec: Any) -> str:
    if isinstance(spec, dict) and isinstance(spec.get("as"), str):
        return str(spec["as"])
    try:
        return _build_metric(spec).name
    except (TypeError, ValueError, KeyError) as exc:
        raise TrainingConfigError(f"metric {spec!r} cannot be built: {exc}") from exc


def _check_parameter_spec(spec: ParameterSpec, components: dict[str, str]) -> None:
    """The parts of a parameter that can be checked without resolving objects."""
    if not isinstance(spec.name, str) or not spec.name:
        raise TrainingConfigError(f"parameter name must be a non-empty string, got {spec.name!r}")
    for key in ("component", "attr", "attr_path"):
        value = getattr(spec, key)
        if value is not None and not isinstance(value, str):
            raise TrainingConfigError(
                f"parameter {spec.name!r} {key} must be a string, got {value!r}"
            )
    if spec.bounds is not None and spec.bounds[0] > spec.bounds[1]:
        raise TrainingConfigError(f"parameter {spec.name!r} has bounds low > high: {spec.bounds!r}")
    if not (spec.attr_path or spec.attr):
        raise TrainingConfigError(f"parameter {spec.name!r} needs an 'attr' or 'attr_path'")
    if spec.component is None:
        raise TrainingConfigError(f"parameter {spec.name!r} needs a 'component'")
    if spec.component not in components:
        close = difflib.get_close_matches(spec.component, sorted(components), n=1, cutoff=0.6)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        raise TrainingConfigError(
            f"parameter {spec.name!r} references unknown component {spec.component!r}{hint}; "
            f"declare it under target.components"
        )


def _validate_metric_spec(spec: Any) -> None:
    """Check one ``metrics:`` entry: a name, or a ``{"name": ..., **options}`` mapping.

    Built at parse time, so a metric that needs arguments -- ``field_match``
    needs a ``field`` -- fails with a config error naming the fix, not a raw
    ``TypeError`` from deep inside harness construction.
    """
    if isinstance(spec, dict):
        name = spec.get("name")
        if not isinstance(name, str) or metric_factory(name) is None:
            raise TrainingConfigError(
                f"metric mapping {spec!r} needs a 'name' from {available_metric_names()}"
            )
        reported = spec.get("as")
        if "as" in spec and (not isinstance(reported, str) or not reported.strip()):
            raise TrainingConfigError(
                f"metric {name!r}: 'as' must be a non-empty name, got {reported!r}"
            )
        try:
            _resolve_check(_without_alias(spec), None, {})
        except (TypeError, ValueError, KeyError) as exc:
            raise TrainingConfigError(
                f"metric {name!r} cannot be built from {spec!r}: {exc}"
            ) from exc
        return
    if not isinstance(spec, str) or metric_factory(spec) is None:
        raise TrainingConfigError(f"Unknown metric {spec!r}. Available: {available_metric_names()}")
    try:
        get_metric(spec)
    except TypeError as exc:
        raise TrainingConfigError(
            f"metric {spec!r} needs options and cannot be named alone; write it as a "
            f'mapping, e.g. {{"name": "{spec}", "field": "lane"}}'
        ) from exc


def _without_alias(spec: dict[str, Any]) -> dict[str, Any]:
    """The metric's own options: ``as`` renames the metric, it is not one of them."""
    return {key: value for key, value in spec.items() if key != "as"}


def _build_metric(spec: Any) -> Metric:
    if isinstance(spec, dict):
        metric = _resolve_check(_without_alias(spec), None, {})
        reported = spec.get("as")
        return metric.renamed(reported) if isinstance(reported, str) else metric
    return get_metric(spec)


def _parse_parameter_spec(raw: Any) -> ParameterSpec:
    if not isinstance(raw, dict) or "name" not in raw or "kind" not in raw:
        raise TrainingConfigError("each parameter needs at least 'name' and 'kind'")
    _reject_unknown_keys(f"parameter {raw['name']!r}", raw, _PARAMETER_KEYS)
    _coerce_kind(raw["kind"])  # validates
    for key in ("step", "max_temperature"):
        if raw.get(key) is not None:
            _number(f"parameter {raw['name']!r}", raw, key, float, None)
    if raw.get("candidates") is not None and not isinstance(raw["candidates"], list):
        raise TrainingConfigError(f"parameter {raw['name']!r} candidates must be a list")
    bounds = raw.get("bounds")
    if bounds is not None:
        if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2):
            raise TrainingConfigError(f"parameter {raw['name']!r} bounds must be [low, high]")
        if not all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in bounds):
            raise TrainingConfigError(
                f"parameter {raw['name']!r} bounds must be two numbers, got {list(bounds)!r}"
            )
        bounds = (bounds[0], bounds[1])
    return ParameterSpec(
        name=raw["name"],
        kind=raw["kind"],
        component=raw.get("component"),
        attr=raw.get("attr"),
        attr_path=raw.get("attr_path"),
        bounds=bounds,
        candidates=raw.get("candidates"),
        step=raw.get("step"),
        max_temperature=raw.get("max_temperature"),
    )


def _coerce_kind(kind: str) -> ParameterKind:
    try:
        return ParameterKind(kind)
    except ValueError as exc:
        valid = [k.value for k in ParameterKind]
        raise TrainingConfigError(f"Unknown parameter kind {kind!r}. Valid: {valid}") from exc


# --------------------------------------------------------------------------- #
# Object resolution                                                           #
# --------------------------------------------------------------------------- #


def _resolve_object(spec: str) -> Any:
    """Resolve a ``"module:attribute"`` spec, optionally calling a ``...()`` factory."""
    call = spec.endswith("()")
    ref = spec[:-2] if call else spec
    if ":" not in ref:
        raise TrainingConfigError(f"Object spec must be 'module:attribute', got {spec!r}")
    module_name, _, attr_path = ref.partition(":")
    try:
        obj: Any = importlib.import_module(module_name)
    except ImportError as exc:
        raise TrainingConfigError(f"Could not import module {module_name!r}: {exc}") from exc
    for part in attr_path.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError as exc:
            raise TrainingConfigError(
                f"{module_name!r} has no attribute path {attr_path!r}"
            ) from exc
    if call:
        obj = obj()
    return obj


def _attr_getter_setter(
    obj: Any, attr_path: str
) -> tuple[Callable[[], Any], Callable[[Any], None]]:
    """Build live getter/setter for ``obj.<dotted.attr.path>``."""
    parts = attr_path.split(".")
    parent_path, leaf = parts[:-1], parts[-1]

    def _parent() -> Any:
        cur = obj
        for p in parent_path:
            cur = getattr(cur, p)
        return cur

    # Bind-time check: every segment must already exist. A misspelt ``attr``
    # used to read as ``None`` and "set" by creating a brand-new attribute the
    # agent never looks at -- so the optimizer tuned a knob wired to nothing and
    # reported whatever noise the evaluations produced.
    cur = obj
    for depth, part in enumerate(parts):
        if not hasattr(cur, part):
            where = ".".join(parts[:depth]) or type(obj).__name__
            public = [n for n in dir(cur) if not n.startswith("_")]
            close = difflib.get_close_matches(part, public, n=1, cutoff=0.6)
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            raise TrainingConfigError(
                f"attribute path {attr_path!r} does not exist: {where} "
                f"({type(cur).__name__}) has no attribute {part!r}{hint}"
            )
        cur = getattr(cur, part)

    def _getter() -> Any:
        return getattr(_parent(), leaf, None)

    # Directions in which a numeric write left the reading where it was. A
    # component that clamps (``temperature`` capped at 1.0) swallows writes on
    # one side only; one that ignores writes swallows them on both.
    swallowed: set[str] = set()
    warned: set[str] = set()

    def _is_number(candidate: Any) -> bool:
        return isinstance(candidate, (int, float)) and not isinstance(candidate, bool)

    def _setter(value: Any) -> None:
        parent = _parent()
        before = getattr(parent, leaf, None)
        setattr(parent, leaf, value)
        after = getattr(parent, leaf, None)
        try:
            stuck = bool(after != value)
            unchanged = bool(after == before)
        except Exception:  # noqa: BLE001 - values with exotic equality (arrays, ...)
            return
        if not stuck:
            return
        if unchanged and _is_number(value) and _is_number(before):
            # Possibly a clamp: the reading already sits on the limit and the
            # candidate lies beyond it. That is the component doing its job,
            # so it is a warning -- until a write on the *other* side is
            # swallowed too, which no clamp explains.
            swallowed.add("up" if value > before else "down")
            if len(swallowed) < 2:
                if "clamp" not in warned:
                    warned.add("clamp")
                    logger.warning(
                        "attribute %s was set to %r but still reads %r; the component "
                        "appears to clamp it. Narrow the parameter's bounds to the range "
                        "the component accepts.",
                        attr_path,
                        value,
                        after,
                    )
                return
        if unchanged:
            # The write was swallowed (a read-only property, a framework object
            # that copies its config at construction): every candidate would
            # run the same agent while being scored as different.
            raise TrainingConfigError(
                f"setting {attr_path!r} to {value!r} had no effect: it still reads "
                f"{after!r}. The attribute is not writable in place; bind a different "
                f"attribute, or rebuild the component in your runner."
            )
        logger.warning(
            "attribute %s was set to %r but reads back as %r; the component coerced it.",
            attr_path,
            value,
            after,
        )

    return _getter, _setter


# --------------------------------------------------------------------------- #
# Building live objects                                                       #
# --------------------------------------------------------------------------- #


def build_dataset(spec: DatasetSpec) -> GoldenDataset:
    return _load_dataset(spec.path, spec.format, spec.input_key, spec.expected_key)


def _load_dataset(
    path: str, fmt: str | None, input_key: str | None, expected_key: str | None
) -> GoldenDataset:
    p = Path(path)
    if not p.exists():
        raise TrainingConfigError(f"Dataset file not found: {p}")
    fmt = _dataset_format(path, fmt)
    kw = {"input_key": input_key, "expected_key": expected_key}
    try:
        if fmt in ("jsonl", "ndjson"):
            return GoldenDataset.from_jsonl(str(p), **kw)
        if fmt == "json":
            return GoldenDataset.from_json(str(p), **kw)
        if fmt == "csv":
            return GoldenDataset.from_csv(str(p), **kw)
    except Exception as exc:  # noqa: BLE001
        raise TrainingConfigError(f"Failed to load dataset {p} as {fmt!r}: {exc}") from exc
    raise TrainingConfigError(f"Unknown dataset format {fmt!r} (use jsonl/json/csv)")


def build_judge(spec: JudgeSpec | None) -> Any:
    """Build an LLM judge from a :class:`JudgeSpec` (or ``None``)."""
    if spec is None:
        return None
    from adapt_agent.optimization.judges import JUDGE_REGISTRY, get_judge
    from adapt_agent.optimization.retry import DEFAULT_RETRY_POLICY

    extra = dict(spec.extra)
    extra.pop("system", None)  # no effect on a judge; see parse_training_config
    kw: dict[str, Any] = {
        "adversarial": spec.adversarial,
        "scale": spec.scale,
        "pass_threshold": spec.pass_threshold,
        "score_is_normalized": spec.score_is_normalized,
    }
    deadline = extra.pop("retry_deadline", None)
    if deadline is not None:
        kw["retry"] = dataclasses.replace(DEFAULT_RETRY_POLICY, deadline=float(deadline))
    # Sampling/transport options belong to the provider, the rest to the judge.
    provider_options: dict[str, Any] = {}
    for key in ("temperature", "max_tokens", "timeout", "requests_per_minute", "tokens_per_minute"):
        if key in extra:
            provider_options[key] = extra.pop(key)
    kw.update(extra)
    provider = spec.provider.lower()
    try:
        if provider in JUDGE_REGISTRY:
            return get_judge(provider, model=spec.model, **kw, **provider_options)
        # Fall back to a raw provider (e.g. "echo"/"callable") wrapped in LLMJudge.
        from adapt_agent.optimization.judge import LLMJudge
        from adapt_agent.optimization.providers import get_provider

        prov_kw: dict[str, Any] = dict(provider_options)
        if spec.model is not None:
            prov_kw["model"] = spec.model
        return LLMJudge(get_provider(provider, **prov_kw), **kw)
    except KeyError as exc:
        raise TrainingConfigError(f"Unknown judge provider {spec.provider!r}: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise TrainingConfigError(f"Failed to build judge: {exc}") from exc


def build_harness(config: TrainingConfig, judge: Any) -> EvaluationHarness:
    metrics: list[Metric] = [_build_metric(spec) for spec in config.metrics]
    judge_metric_name: str | None = None
    if judge is not None and config.judge is not None:
        judge_metric_name = config.judge.metric_name
        metrics.append(judge.as_metric(judge_metric_name, criteria=config.judge.criteria))
    if not metrics:
        raise TrainingConfigError("no metrics configured: list 'metrics' or add a 'judge'")
    primary = config.primary_metric
    if primary is None:
        primary = judge_metric_name if judge_metric_name is not None else metrics[0].name
    names = [m.name for m in metrics]
    if primary not in names:
        raise TrainingConfigError(
            f"primary_metric {primary!r} is not among configured metrics {names}"
        )
    return EvaluationHarness(metrics, primary_metric=primary)


def configured_target(entry: Any, components: dict[str, Any], name: str) -> OptimizableAgent:
    if isinstance(entry, OptimizableAgent) and components:
        return OptimizableAgent.from_components(
            components, runner=entry.run, parameters=entry.parameters, name=name
        )
    if entry is None and not components:
        raise TrainingConfigError("target needs an entrypoint/runner or components")
    return wrap(entry, components=components or None, name=name)


def build_target(
    config: TrainingConfig, *, harness: EvaluationHarness | None = None
) -> OptimizableAgent:
    target_spec = config.target
    components = {name: _resolve_object(ref) for name, ref in target_spec.components.items()}
    reference = target_spec.runner or target_spec.entrypoint
    entry = _resolve_object(reference) if reference else None
    try:
        agent = configured_target(entry, components, target_spec.name)
    except TrainingConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise TrainingConfigError(f"could not build target: {exc}") from exc

    if harness is not None and not target_spec.runner:
        sources = [entry] if entry is not None else components.values()
        if any(detect(obj) for obj in sources):
            harness.output_extractor = _choose_extractor(harness.metrics)

    for pspec in config.parameters:
        try:
            agent.add_parameter(_build_parameter(pspec, components))
        except TrainingConfigError:
            raise
        except ValueError as exc:
            # Most likely a name clash with an auto-introspected parameter.
            raise TrainingConfigError(
                f"parameter {pspec.name!r} could not be added ({exc}); it may collide "
                f"with an auto-introspected parameter -- rename it or drop the explicit "
                f"declaration"
            ) from exc
    return agent


def _build_parameter(spec: ParameterSpec, components: dict[str, Any]) -> Parameter:
    kind = _coerce_kind(spec.kind)
    bounds = _validate_bounds(spec)

    if spec.candidates is not None and not (spec.attr or spec.attr_path):
        raise TrainingConfigError(
            f"parameter {spec.name!r} with candidates still needs an attr/attr_path to bind to"
        )

    attr_path = spec.attr_path or spec.attr
    if not attr_path:
        raise TrainingConfigError(f"parameter {spec.name!r} needs an 'attr' or 'attr_path'")

    if spec.component is None:
        raise TrainingConfigError(f"parameter {spec.name!r} needs a 'component'")
    obj = components.get(spec.component)
    if obj is None:
        raise TrainingConfigError(
            f"parameter {spec.name!r} references unknown component {spec.component!r}; "
            f"declare it under target.components"
        )

    getter, setter = _attr_getter_setter(obj, attr_path)
    return Parameter(
        name=spec.name,
        kind=kind,
        value=getter(),
        candidates=spec.candidates,
        bounds=bounds,
        step=spec.step,
        getter=getter,
        setter=setter,
        component=spec.component,
    )


def _validate_bounds(spec: ParameterSpec) -> tuple[float, float] | None:
    """Validate/clamp numeric bounds; temperature ranges are clamped, not fatal."""
    if spec.bounds is None:
        return None
    low, high = spec.bounds
    if low > high:
        raise TrainingConfigError(f"parameter {spec.name!r} has bounds low > high: {spec.bounds!r}")
    is_temperature = "temperature" in (spec.attr_path or spec.attr or spec.name or "").lower()
    if is_temperature:
        max_temp = (
            spec.max_temperature if spec.max_temperature is not None else _DEFAULT_MAX_TEMPERATURE
        )
        # Clamp BOTH ends into [0, max_temp] so a range entirely above the max
        # (e.g. [3.0, 4.0] with max 2.0) collapses to a valid (2.0, 2.0) rather
        # than an inverted (3.0, 2.0) that would later fail Parameter validation.
        clamped_low = min(max(low, 0.0), max_temp)
        clamped_high = min(max(high, 0.0), max_temp)
        if (clamped_low, clamped_high) != (low, high):
            logger.warning(
                "parameter %s temperature bounds %s exceed the allowable range "
                "[0, %s]; clamping to (%s, %s).",
                spec.name,
                spec.bounds,
                max_temp,
                clamped_low,
                clamped_high,
            )
        return (clamped_low, clamped_high)
    return (low, high)


# --------------------------------------------------------------------------- #
# Optimizer assembly + run                                                    #
# --------------------------------------------------------------------------- #


def _optional_number(raw: dict[str, Any], key: str, kind: type) -> Any:
    """``optimizer.<key>`` as ``kind``, or ``None`` when absent or null."""
    # `_number` refuses booleans and, for an int, a fractional value:
    # ``repeats: 2.7`` used to run with 2 and ``repeats: true`` with 1.
    return _number("optimizer", raw, key, kind, None)


def _positive_limit(raw: dict[str, Any], key: str, kind: type) -> Any:
    """``optimizer.<key>`` as a run limit: absent/null (no limit) or greater than 0."""
    value = _optional_number(raw, key, kind)
    if value is not None:
        _require(value > 0, f"optimizer.{key}", "a number greater than 0", value)
    return value


def _checkpoint_path(raw: dict[str, Any]) -> str | None:
    value = raw.get("checkpoint_path")
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise TrainingConfigError(f"optimizer.checkpoint_path must be a file path, got {value!r}")
    return value


def _checkpoint_tag(raw: dict[str, Any]) -> str | None:
    value = raw.get("checkpoint_tag")
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise TrainingConfigError(f"optimizer.checkpoint_tag must be a label, got {value!r}")
    return value


def _verify_mode(raw: dict[str, Any]) -> str | None:
    value = raw.get("verify")
    if value is None:
        return None
    if value not in ("holdout", "cv"):
        raise TrainingConfigError(f"optimizer.verify must be 'holdout' or 'cv', got {value!r}")
    return str(value)


_CONSTRAINT_TEXT = re.compile(r"^\s*(<=|>=)\s*([-+0-9.eE]+)\s*(absolute|relative)?\s*$")


def parse_constraint_specs(raw: Any) -> dict[str, Any] | None:
    """``optimizer.constraints`` as the mapping :class:`Optimizer` takes.

    Each value is written either as text, ``"<= 1.2"`` (relative to the
    baseline) or ``">= 0.95 absolute"``, or as a list, ``["<=", 1.2]`` or
    ``[">=", 0.95, "absolute"]``.

    Raises:
        TrainingConfigError: On anything else, naming the constraint.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TrainingConfigError(
            "optimizer.constraints must be a mapping of measure to a bound, "
            f"e.g. {{latency_p95: '<= 1.2'}}; got {raw!r}"
        )
    parsed: dict[str, Any] = {}
    for name, spec in raw.items():
        where = f"optimizer.constraints.{name}"
        if isinstance(spec, str):
            match = _CONSTRAINT_TEXT.match(spec)
            if match is None:
                raise TrainingConfigError(
                    f"{where} must look like '<= 1.2' or '>= 0.95 absolute', got {spec!r}"
                )
            try:
                limit = float(match.group(2))
            except ValueError:
                raise TrainingConfigError(f"{where}: {match.group(2)!r} is not a number") from None
            spec = [match.group(1), limit, match.group(3) or "relative"]
        if not isinstance(spec, (list, tuple)) or len(spec) not in (2, 3):
            raise TrainingConfigError(
                f"{where} must be '<= 1.2', [op, limit] or [op, limit, 'absolute'], got {spec!r}"
            )
        op, limit = spec[0], spec[1]
        mode = spec[2] if len(spec) == 3 else "relative"
        if op not in ("<=", ">="):
            raise TrainingConfigError(f"{where}: the comparison must be '<=' or '>=', got {op!r}")
        if isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit != limit:
            raise TrainingConfigError(f"{where}: the bound must be a number, got {limit!r}")
        if mode not in ("relative", "absolute"):
            raise TrainingConfigError(
                f"{where}: the mode must be 'relative' or 'absolute', got {mode!r}"
            )
        parsed[str(name)] = (op, float(limit), mode) if mode == "absolute" else (op, float(limit))
    return parsed or None


def _optional_bool(raw: dict[str, Any], key: str) -> bool | None:
    """``optimizer.<key>`` as a bool, or ``None`` when absent or null."""
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise TrainingConfigError(f"optimizer.{key} must be true or false, got {value!r}")
    return value


def _pipeline_acceptance_kwargs(spec: OptimizerSpec) -> dict[str, Any]:
    """Acceptance settings the default pipeline takes.

    ``make_default_optimizer`` exposes no ``detect_nondeterminism`` switch, so a
    config that sets it for the default pipeline is refused rather than
    accepted and ignored.
    """
    kwargs = spec.acceptance_kwargs()
    if "detect_nondeterminism" in kwargs:
        raise TrainingConfigError(
            "optimizer.detect_nondeterminism is not supported by the 'default' pipeline; "
            "set optimizer.repeats explicitly, or choose a single strategy"
        )
    return kwargs


def build_optimizer(config: TrainingConfig, harness: EvaluationHarness, judge: Any) -> Optimizer:
    spec = config.optimizer
    common: dict[str, Any] = {
        "max_evals": spec.max_evals,
        "seed": spec.seed,
        "verbose": spec.verbose,
        **spec.acceptance_kwargs(),
        **spec.limit_kwargs(),
        **spec.verification_kwargs(),
    }
    if spec.min_improvement is not None:
        common["min_improvement"] = spec.min_improvement

    if spec.type == "default":
        # `default` is a fixed multi-stage pipeline, so `kinds` does not apply,
        # but `min_improvement` and an explicit `suggest_tools: false` must be
        # honoured. Pass suggest_tools=None to keep the judge-driven default.
        return make_default_optimizer(
            harness,
            judge=judge,
            max_evals=spec.max_evals,
            seed=spec.seed,
            verbose=spec.verbose,
            min_improvement=spec.min_improvement,
            suggest_tools=None if spec.suggest_tools else False,
            **_pipeline_acceptance_kwargs(spec),
            **spec.limit_kwargs(),
            **spec.verification_kwargs(),
        )

    cls = _OPTIMIZER_TYPES[spec.type]
    kwargs: dict[str, Any] = dict(common)
    kwargs["judge"] = judge
    # All optimizers accept suggest_tools (base Optimizer); honour the config key
    # for every strategy rather than silently dropping it for grid/random.
    kwargs["suggest_tools"] = spec.suggest_tools and judge is not None
    if spec.type == "coordinate_ascent" and spec.kinds:
        kwargs["kinds"] = tuple(_coerce_kind(k) for k in spec.kinds)
    optimizer: Optimizer = cls(harness, **kwargs)
    return optimizer


#: Run limits ``run_training`` accepts as keyword overrides of the config's own.
RUN_LIMIT_KEYS = (
    "max_agent_calls",
    "max_seconds",
    "max_tokens",
    "max_cost",
    "timeout",
    "checkpoint_path",
)
#: Further per-run overrides ``run_training`` accepts: how the verdict is
#: reached, the guardrails, and the checkpoint's label.
RUN_OVERRIDE_KEYS = (*RUN_LIMIT_KEYS, "verify", "cv_folds", "constraints", "checkpoint_tag")
_UNORDERED_OVERRIDES = frozenset({"checkpoint_path", "verify", "constraints", "checkpoint_tag"})


def training_limits(config: TrainingConfig, limits: dict[str, Any]) -> TrainingConfig:
    unknown = sorted(set(limits) - set(RUN_OVERRIDE_KEYS))
    if unknown:
        raise TypeError(f"run_training() got unexpected run limit(s): {', '.join(unknown)}")
    overrides = {key: value for key, value in limits.items() if value is not None}
    if overrides:
        for key, value in overrides.items():
            if key not in _UNORDERED_OVERRIDES and not value > 0:
                raise TrainingConfigError(f"{key} must be greater than 0, got {value!r}")
        if "checkpoint_path" in overrides:
            overrides["checkpoint_path"] = str(overrides["checkpoint_path"])
        config = dataclasses.replace(
            config, optimizer=dataclasses.replace(config.optimizer, **overrides)
        )

    return config


def training_harness(config: TrainingConfig) -> tuple[EvaluationHarness, Any]:
    judge = build_judge(config.judge)
    check_ready = getattr(judge, "check_ready", None)
    if callable(check_ready):
        try:
            check_ready()
        except Exception as exc:  # noqa: BLE001 - reported as a config problem
            raise TrainingConfigError(
                f"judge provider {config.judge.provider if config.judge else ''!r} "
                f"cannot be used: {type(exc).__name__}: {exc}"
            ) from exc
    harness = build_harness(config, judge)
    if config.optimizer.timeout is not None:
        harness.timeout = config.optimizer.timeout
    return harness, judge


def run_training(config: TrainingConfig | str | Path, **limits: Any) -> OptimizationResult:
    """Run an end-to-end training/optimization pass from a config (or config path).

    Returns the :class:`OptimizationResult` with the best configuration already
    applied in place to the live agent, plus any advisory ``recommendations`` the
    judge proposed (e.g. new tools/skills to add).

    ``limits`` overrides the config's ``optimizer`` run limits for this run:
    ``max_agent_calls``, ``max_seconds``, ``max_tokens``, ``max_cost``, ``timeout`` (per agent
    call, seconds) and ``checkpoint_path``; and, likewise, ``verify``,
    ``cv_folds``, ``constraints`` and ``checkpoint_tag``. ``None`` leaves the
    config's value.
    """
    if not isinstance(config, TrainingConfig):
        config = load_training_config(config)
    config = training_limits(config, limits)
    harness, judge = training_harness(config)
    target = build_target(config, harness=harness)
    optimizer = build_optimizer(config, harness, judge)

    val_dataset = None
    if config.dataset.val_path:
        val_dataset = _load_dataset(
            config.dataset.val_path,
            config.dataset.format,
            config.dataset.input_key,
            config.dataset.expected_key,
        )
    dataset = build_dataset(config.dataset)
    if not dataset:
        raise TrainingConfigError("dataset is empty")

    return optimizer.optimize(target, dataset, val_dataset=val_dataset)


__all__ = [
    "TrainingConfig",
    "TargetSpec",
    "DatasetSpec",
    "JudgeSpec",
    "OptimizerSpec",
    "ParameterSpec",
    "TrainingConfigError",
    "JUDGE_KEYS",
    "parse_constraint_specs",
    "DEFAULT_ANTHROPIC_MODEL",
    "load_training_config",
    "parse_training_config",
    "validate_training_config",
    "build_dataset",
    "build_judge",
    "build_harness",
    "build_target",
    "build_optimizer",
    "run_training",
]
