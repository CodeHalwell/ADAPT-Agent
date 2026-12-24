"""Tunable parameters and search spaces for agent optimization.

The optimization subsystem treats *any* agent -- a single "mega" agent, six
specialist agents, an orchestrator with sub-agents, or a multi-step workflow --
as a flat collection of :class:`Parameter` objects. A parameter is one knob that
can be read and written on a live framework object (a prompt, a model name, a
temperature, a few-shot example block, a routing threshold, a tool allow-list).

This module is deliberately framework-agnostic and dependency-free. Framework
*introspection* (turning a CrewAI ``Crew`` or a Pydantic AI ``Agent`` into a list
of parameters) lives in :mod:`adapt_agent.optimization.introspection`; here we
only define the data model and the helpers an optimizer needs to enumerate,
sample, apply, snapshot, and restore parameter values.
"""

from __future__ import annotations

import logging
import random
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from adapt_agent.exceptions import ConfigApplyError, ParameterWriteError

logger = logging.getLogger(__name__)


class ParameterKind(str, Enum):  # noqa: UP042 - preserve the public string representation
    """The category of an optimizable knob.

    The string values are stable identifiers usable in configs and reports.
    """

    PROMPT = "prompt"  # system prompts, instructions, role/goal/backstory
    FEW_SHOT = "few_shot"  # in-context example blocks bootstrapped from data
    MODEL = "model"  # model / deployment identifier
    HYPERPARAM = "hyperparam"  # temperature, top_p, max_tokens, ...
    ROUTING = "routing"  # orchestrator routing / handoff / topology knobs
    TOOL = "tool"  # framework tools / functions allow-lists and selection
    SKILL = "skill"  # named skills / plugins (e.g. Semantic-Kernel skills)


_WEB_ADDRESS = re.compile(r"https?://", re.IGNORECASE)


def holds_address(value: Any) -> bool:
    """Whether ``value`` is text with a web address in it.

    Such a value is no model name: ``huggingface_hub`` and LiteLLM read it as
    the server to ask, and send it the messages and, in some cases, the API key.
    """
    return isinstance(value, str) and _WEB_ADDRESS.search(value) is not None


def detach(value: Any) -> Any:
    """A copy of ``value`` that shares no list, dict or set with the original.

    Only the built-in containers are rebuilt (recursively); everything inside
    them -- strings, numbers, tools, clients -- is the same object, so nothing
    that cannot be copied is touched and identity-based comparisons of live
    objects still hold.
    """
    kind = type(value)
    if kind is list:
        return [detach(v) for v in value]
    if kind is tuple:
        return tuple(detach(v) for v in value)
    if kind is dict:
        return {k: detach(v) for k, v in value.items()}
    if kind is set:
        return set(value)
    return value


@dataclass
class Parameter:
    """A single tunable knob bound to a live agent component.

    A parameter is the unit the optimizer manipulates. It carries both a
    *search space* (discrete ``candidates`` and/or numeric ``bounds``) and the
    *binding* (``getter`` / ``setter``) that lets an optimizer read the current
    value off a framework object and write a new one back in place.

    Args:
        name: Unique, stable identifier, conventionally ``"<component>.<knob>"``
            (e.g. ``"researcher.system_prompt"``). Used as the key in candidate
            configurations and in optimization reports.
        kind: The :class:`ParameterKind` category.
        value: The current value. When a ``getter`` is supplied this is treated
            as a cached default; :meth:`read` always prefers the live getter.
        candidates: Optional explicit list of discrete candidate values forming
            the search space for this parameter.
        bounds: Optional ``(low, high)`` numeric range (inclusive) for continuous
            or integer hyperparameters.
        step: Optional step size used when gridding a numeric ``bounds`` range.
        getter: Optional zero-arg callable returning the live value.
        setter: Optional one-arg callable that writes a value onto the live
            component. A parameter without a setter is read-only and is skipped
            by optimizers (it still appears in reports for transparency).
        component: Optional name of the sub-agent / node this knob belongs to.
        mutable: When ``False`` the optimizer never changes this parameter even
            if a setter exists (useful for pinning a known-good value).
        metadata: Free-form annotations (framework name, source attribute, ...).

    ``_write_failed`` is ``True`` while the most recent :meth:`write` failed and
    is cleared by the next successful one. It is informational only and not
    part of the public constructor contract: a failed write raises
    :class:`~adapt_agent.exceptions.ParameterWriteError`, and no longer retires
    the parameter (a setter rejecting *one* value -- a validated field refusing
    ``temperature=3.0`` -- says nothing about the others).
    """

    name: str
    kind: ParameterKind
    value: Any = None
    candidates: list[Any] | None = None
    bounds: tuple[float, float] | None = None
    step: float | None = None
    getter: Callable[[], Any] | None = None
    setter: Callable[[Any], None] | None = None
    component: str | None = None
    mutable: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    #: The most recent :meth:`write` failed (see the class docstring).
    _write_failed: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("Parameter.name must be a non-empty string")
        if not isinstance(self.kind, ParameterKind):
            # Accept the raw string value for ergonomics.
            self.kind = ParameterKind(self.kind)
        if self.bounds is not None:
            low, high = self.bounds
            if low > high:
                raise ValueError(f"Parameter {self.name!r} bounds low > high: {self.bounds!r}")

    @property
    def optimizable(self) -> bool:
        """``True`` if an optimizer is allowed to change this parameter.

        A write that fails does **not** change this: the value that was
        refused is recorded as a failed candidate and the others are still
        tried (see :meth:`write`).
        """
        return self.mutable and self.setter is not None

    def read(self) -> Any:
        """Return the live value (via ``getter``) or the cached ``value``."""
        if self.getter is not None:
            try:
                return self.getter()
            except Exception:
                return self.value  # a flaky getter must never crash a run: the last known value
        return self.value

    def write(self, new_value: Any) -> None:
        """Write ``new_value`` onto the live component and update the cache.

        Raises:
            ValueError: If the parameter has no setter (it is read-only).
            ParameterWriteError: If the setter raised, or ran without effect --
                the live value still reads as what it was before, and that is
                not ``new_value``. Either way the value was **not** applied,
                and saying nothing would let whatever is measured next be
                attributed to a configuration the agent never had. ``value``
                is left unchanged. The parameter stays optimizable: one
                refused value is a failed candidate, not a dead knob.
        """
        if self.setter is None:
            raise ValueError(f"Parameter {self.name!r} is read-only (no setter)")
        before = _MISSING
        if self.getter is not None:
            try:
                before = self.getter()
            except Exception:
                before = _MISSING
        try:
            # A copy: an agent appending to its few-shot list must not edit the candidate.
            self.setter(detach(new_value))
        except Exception as exc:
            self._write_failed = True
            raise ParameterWriteError(
                f"Parameter {self.name!r}: the setter rejected {short(new_value)} "
                f"({type(exc).__name__}: {exc})",
                parameter=self.name,
            ) from exc
        if before is not _MISSING and self.getter is not None:
            try:
                after = self.getter()
            except Exception:
                after = _MISSING
            if (
                after is not _MISSING
                and not same(after, new_value)
                and same(after, before)
                and not same(before, new_value)
            ):
                # Nothing changed. (Reading back a *third* value is a setter normalising: fine.)
                self._write_failed = True
                raise ParameterWriteError(
                    f"Parameter {self.name!r}: writing {short(new_value)} had no effect "
                    f"(it still reads {short(after)}); the setter and getter are not bound "
                    "to the same live value",
                    parameter=self.name,
                )
        self._write_failed = False
        self.value = new_value

    def violation(self, value: Any) -> str | None:
        """Why ``value`` is not allowed for this parameter, or ``None``.

        Numeric ``bounds`` are a constraint. ``candidates`` are a constraint
        only for a **closed choice**: a model, hyperparameter or routing knob
        that declares candidates and no bounds. There the list is the set of
        values that exist (deployments, enum members), and a value outside it
        is a typo or a stale file. For prompts, few-shot blocks, tools and
        skills the candidates are a *search space*: proposers legitimately
        write values outside them (an LLM-rewritten prompt, a tool subset).
        The value the parameter currently holds is always allowed.

        A model that declares no candidates takes any name, but no web address
        (see :meth:`address_violation`).
        """
        if self.bounds is not None:
            return self._bounds_violation(value, self.bounds)
        if self.candidates and self.kind in _CLOSED_CHOICE_KINDS:
            return self._choice_violation(value, self.candidates)
        return self.address_violation(value)

    def address_violation(self, value: Any) -> str | None:
        """Why ``value`` may not be this parameter's model if it is a web address, or ``None``.

        Some clients send the request, and in some cases the API key, to a
        model that is an address. So a config may name a model, but only the
        code may name a server: as one of the ``candidates``, or as the value
        the parameter already holds.
        """
        if self.kind is not ParameterKind.MODEL or not holds_address(value):
            return None
        if any(same(value, option) for option in self.candidates or ()) or self._holds(value):
            return None
        return (
            f"{short(value)} is a web address, not a model name; requests, and the API key with "
            "them, could go there. Name the server in the agent's code instead"
        )

    def _holds(self, value: Any) -> bool:
        """Whether ``value`` is what the parameter reads as now."""
        try:
            return same(value, self.read())
        except Exception:
            return False

    def _bounds_violation(self, value: Any, bounds: tuple[float, float]) -> str | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{short(value)} must be a number within bounds {bounds!r}"
        low, high = bounds
        if value != value or value < low or value > high:  # NaN, or out of range
            return f"{value!r} is outside bounds [{low!r}, {high!r}]"
        return None

    def _choice_violation(self, value: Any, candidates: list[Any]) -> str | None:
        if any(same(value, option) for option in candidates) or self._holds(value):
            return None
        return f"{short(value)} is not one of the declared candidates {candidates!r}"

    def enumerate_candidates(self, *, numeric_points: int = 5) -> list[Any]:
        """Return the discrete search space for this parameter.

        Explicit ``candidates`` take priority. Otherwise, if numeric ``bounds``
        are present, a grid is produced: stepped by ``step`` when given, else
        ``numeric_points`` evenly spaced points. Falls back to the single current
        value when nothing else is known.
        """
        if self.candidates:
            return list(self.candidates)
        if self.bounds is not None:
            low, high = self.bounds
            if self.step:
                points: list[Any] = []
                current = low
                # Guard against zero/negative step producing an infinite loop.
                step = abs(self.step) or (high - low or 1.0)
                while current <= high + 1e-9:
                    points.append(self._coerce_numeric(current))
                    current += step
                return points or [self._coerce_numeric(low)]
            if numeric_points <= 1 or high == low:
                return [self._coerce_numeric(low)]
            span = high - low
            return [
                self._coerce_numeric(low + span * i / (numeric_points - 1))
                for i in range(numeric_points)
            ]
        return [self.read()]

    def sample(self, rng: random.Random) -> Any:
        """Draw a single random value from this parameter's search space."""
        if self.candidates:
            return rng.choice(self.candidates)
        if self.bounds is not None:
            low, high = self.bounds
            raw = rng.uniform(low, high)
            return self._coerce_numeric(raw)
        return self.read()

    def _coerce_numeric(self, raw: float) -> Any:
        """Coerce a grid/sample point to int only for genuinely integer bounds.

        The distinction is by *type*, not value: ``bounds=(1, 50)`` (int literals,
        e.g. ``max_tokens``) yields ints, while ``bounds=(0.0, 2.0)`` (float
        literals, e.g. ``temperature``) stays float -- even though both endpoints
        are whole numbers. This keeps continuous hyperparameters continuous.
        """
        if self.bounds is not None and all(
            isinstance(b, int) and not isinstance(b, bool) for b in self.bounds
        ):
            # Only collapse to int when the step (if any) is also integral.
            if self.step is None or (
                isinstance(self.step, int) and not isinstance(self.step, bool)
            ):
                return int(round(raw))
        return round(raw, 6)


#: Kinds whose ``candidates`` (without ``bounds``) are every legal value, not suggestions.
_CLOSED_CHOICE_KINDS = frozenset(
    {ParameterKind.MODEL, ParameterKind.HYPERPARAM, ParameterKind.ROUTING}
)


class SearchSpace:
    """An ordered, name-indexed collection of :class:`Parameter` objects.

    Wraps the parameters discovered for an agent and provides the bulk
    operations optimizers rely on: snapshot/restore of live values, applying a
    candidate configuration, filtering by kind/component, and enumerating or
    sampling whole-space configurations.
    """

    def __init__(self, parameters: Iterable[Parameter] = ()):
        self._params: dict[str, Parameter] = {}
        for param in parameters:
            self.add(param)

    def add(self, parameter: Parameter, *, replace: bool = False) -> None:
        """Add a parameter.

        Raises :class:`ValueError` on a duplicate name unless ``replace=True``,
        in which case the existing parameter under that name is silently
        dropped first. The default stays a hard error because a same-name
        collision is usually a genuine mistake (a typo, two components that
        happened to introspect to the same name); ``replace=True`` is the
        explicit opt-in for the one case where it is not -- a caller
        deliberately overriding how a knob is read/written (e.g. a hand-built
        getter/setter standing in for one introspection now also discovers).
        """
        if parameter.name in self._params and not replace:
            raise ValueError(f"Duplicate parameter name: {parameter.name!r}")
        self._params[parameter.name] = parameter

    def remove(self, name: str) -> bool:
        """Drop the parameter named ``name``, if present.

        Returns ``True`` if a parameter was removed, ``False`` if ``name``
        was not present -- never raises, so a caller excluding a set of
        candidate names does not need to first check which ones actually
        exist (e.g. because a framework version stopped introspecting one).
        """
        return self._params.pop(name, None) is not None

    def __iter__(self) -> Iterator[Parameter]:
        return iter(self._params.values())

    def __len__(self) -> int:
        return len(self._params)

    def __getitem__(self, name: str) -> Parameter:
        return self._params[name]

    def __contains__(self, name: object) -> bool:
        return name in self._params

    @property
    def names(self) -> list[str]:
        return list(self._params)

    def of_kind(self, kind: ParameterKind) -> list[Parameter]:
        """Return parameters of a given :class:`ParameterKind`."""
        return [p for p in self._params.values() if p.kind is kind]

    def of_component(self, component: str) -> list[Parameter]:
        """Return parameters belonging to a named component / sub-agent."""
        return [p for p in self._params.values() if p.component == component]

    def optimizable(self) -> list[Parameter]:
        """Return only the parameters an optimizer may change."""
        return [p for p in self._params.values() if p.optimizable]

    def snapshot(self) -> dict[str, Any]:
        """Capture the current live value of every parameter.

        Lists, dicts and sets are copied. A getter may hand back the agent's
        own container, and a setter may write into it in place; a snapshot
        that aliased it would silently become whatever was written next, and
        "restore" would then restore the candidate.
        """
        return {name: detach(param.read()) for name, param in self._params.items()}

    def check(self, config: dict[str, Any], *, strict: bool = True) -> ConfigApplyError | None:
        """Validate ``config`` against this space without writing anything.

        Returns the :class:`~adapt_agent.exceptions.ConfigApplyError` that
        :meth:`apply` would raise with the same ``strict``, or ``None`` when
        the config applies cleanly.
        """
        unknown: list[str] = []
        read_only: list[str] = []
        if strict:
            unknown = [name for name in config if name not in self._params]
            read_only = [
                name
                for name in config
                if name in self._params and not self._params[name].optimizable
            ]
        refused = self._refused(
            config, Parameter.violation if strict else Parameter.address_violation
        )
        if not (unknown or read_only or refused):
            return None
        parts: list[str] = []
        if unknown:
            known = ", ".join(sorted(self._params)) or "(none)"
            parts.append(f"unknown parameter(s) {sorted(unknown)!r} (this agent has: {known})")
        if read_only:
            parts.append(f"read-only parameter(s) {sorted(read_only)!r}")
        parts.extend(f"{name}: {problem}" for name, problem in refused.items())
        return ConfigApplyError(
            "Cannot apply configuration: " + "; ".join(parts) + ". Nothing was written.",
            unknown=unknown,
            read_only=read_only,
            out_of_bounds={name: config[name] for name in refused},
        )

    def _refused(
        self, config: dict[str, Any], check: Callable[[Parameter, Any], str | None]
    ) -> dict[str, str]:
        """Why ``check`` refuses a value of ``config``, by parameter name."""
        refused: dict[str, str] = {}
        for name, value in config.items():
            param = self._params.get(name)
            if param is not None and param.optimizable:
                problem = check(param, value)
                if problem is not None:
                    refused[name] = problem
        return refused

    def apply(self, config: dict[str, Any], *, strict: bool = True) -> None:
        """Write a (partial) configuration onto the live components.

        Args:
            config: ``{parameter name: value}``.
            strict: ``True`` (default) validates the whole config first and
                raises :class:`~adapt_agent.exceptions.ConfigApplyError` --
                writing nothing -- when a key names no parameter, names a
                read-only one, or carries a value outside the parameter's
                ``bounds``. A tuned file whose knob was renamed by a framework
                upgrade then fails at load time instead of silently running the
                untuned agent. ``False`` restores the lenient behaviour: such
                keys are skipped and bounds are not checked (for applying one
                config to a deliberately smaller agent). A web address given
                as a model is refused either way (see
                :meth:`Parameter.address_violation`).

        Raises:
            ConfigApplyError: See ``strict``.
            ParameterWriteError: If a setter raised or had no effect. The
                parameters already written by this call are rolled back first,
                so a failed apply leaves the agent as it found it.
        """
        problem = self.check(config, strict=strict)
        if problem is not None:
            raise problem
        previous: dict[str, Any] = {}
        for name, value in config.items():
            param = self._params.get(name)
            if param is None or not param.optimizable:
                continue
            previous[name] = detach(param.read())
            try:
                param.write(value)
            except ParameterWriteError:
                self.restore(dict(reversed(previous.items())))
                raise

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Restore values captured by :meth:`snapshot`.

        Every parameter is attempted, so one failure does not strand the rest.

        Raises:
            ParameterWriteError: If, after trying them all, some parameter's
                live value is still not its snapshot value. A restore that
                fails silently leaves the caller's agent in a candidate state
                it believes it has left.
        """
        failed: list[str] = []
        for name, value in snapshot.items():
            param = self._params.get(name)
            if param is None or param.setter is None:
                continue
            try:
                param.write(value)
            except Exception as exc:
                if same(param.read(), value):
                    # Nothing to restore (a frozen attribute that was never changed, say).
                    param._write_failed = False
                    continue
                logger.error("Could not restore parameter %r: %s", name, exc)
                failed.append(name)
        if failed:
            raise ParameterWriteError(
                f"Could not restore parameter(s) {failed!r} to their snapshot values; the live "
                "agent is NOT in the state the snapshot describes",
                parameter=", ".join(failed),
            )

    def grid(self, *, numeric_points: int = 5, max_configs: int = 256) -> list[dict[str, Any]]:
        """Enumerate the Cartesian product of all optimizable candidate sets.

        The product is bounded by ``max_configs``; once the running product would
        exceed the cap, remaining parameters are pinned to their current value so
        the returned list never explodes combinatorially.
        """
        configs: list[dict[str, Any]] = [{}]
        for param in self.optimizable():
            options = param.enumerate_candidates(numeric_points=numeric_points)
            if len(options) <= 1:
                continue
            if len(configs) * len(options) > max_configs:
                # Budget exhausted: keep this knob at its current value.
                continue
            configs = [dict(cfg, **{param.name: opt}) for cfg in configs for opt in options]
        return configs

    def sample_config(self, rng: random.Random) -> dict[str, Any]:
        """Draw a random whole-space configuration of optimizable parameters."""
        return {param.name: param.sample(rng) for param in self.optimizable()}


_MISSING: Any = object()


def same(a: Any, b: Any) -> bool:
    """Equality that never raises (live objects may compare badly)."""
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


def short(value: Any, limit: int = 60) -> str:
    try:
        text = repr(value)
    except Exception:
        text = f"<{type(value).__name__}>"
    return text if len(text) <= limit else text[: limit - 3] + "..."


__all__ = ["ParameterKind", "Parameter", "SearchSpace"]
