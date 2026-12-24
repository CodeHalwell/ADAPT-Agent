"""Trajectory metrics: score what an agent *did*, not only what it said.

An agent that answers "It is sunny in Paris" without calling the weather tool
has guessed; one that calls ``delete_db`` on the way to a correct answer has
failed. Text metrics cannot tell either from a good run. These metrics read the
:class:`~adapt_agent.optimization.extractors.Trajectory` -- the tool calls, in
order, with their arguments -- recovered from the framework-native result by
:func:`~adapt_agent.optimization.extractors.extract_trajectory`.

A row declares its expectations in the dataset, next to ``input`` / ``expected``
-- the same place a per-row ``check`` lives::

    {"input": "Weather in Paris?", "expected": "sunny",
     "expected_tools": [{"name": "get_weather", "args": {"city": "Paris"}}],
     "forbidden_tools": ["delete_*"], "max_tool_calls": 3}

Expectations a metric reads from the row:

* ``expected_tools`` -- a list of tool names or ``{"name": ..., "args": {...}}``
  mappings (``arguments`` is accepted for ``args``).
* ``forbidden_tools`` -- tool names or glob patterns that must not be called.
* ``max_tool_calls`` / ``max_steps`` -- budgets.

Every metric also takes its expectations as factory arguments, which win over
the row. A row that declares nothing a metric needs is an *error* for that row
(recorded by the harness), never a silent pass: a trajectory check with no
expectation would otherwise report 1.0 for every run. So is a result that does
not say which tools were called, such as plain text: read as "no calls", it
would pass :func:`no_forbidden_tools` whatever the agent did.

How the harness feeds them: an
:class:`~adapt_agent.optimization.evaluation.EvaluationHarness` keeps the *raw*
result of each run (before ``output_extractor`` flattens it to text) and these
metrics recover the trajectory from it, so they compose with text metrics and
with the per-row :func:`~adapt_agent.optimization.metrics.checks` dispatcher
(``"check": "tool_sequence"``). A runner that returns text itself, as
:func:`~adapt_agent.optimization.runners.framework_runner` does, leaves the
result it took the text from in an :class:`AgentRun`. Called directly, they
accept a raw framework result, a :class:`Trajectory`, or the custom-agent dict
form ``{"output": ..., "tool_calls": [...]}``.

:func:`tools_offered` reads the same ``expected_tools``, against what the model
could have called rather than what it did. Only a harness run records that, so
it measures nothing on any other result.
"""

from __future__ import annotations

import contextvars
import dataclasses
import fnmatch
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from functools import cached_property
from typing import Any

from .extractors import (
    CODE_CALL,
    ToolCall,
    Trajectory,
    extract_trajectory,
    extract_usage,
    get,
    is_harness_result,
    is_scalar,
    is_sequence,
    merge_usage,
    read_trajectory,
)
from .metrics import (
    Metric,
    MetricNotApplicable,
    get_metric,
    metric_factory,
    register_metric,
)

_SEQUENCE_MODES = ("exact", "in_order", "any_order", "no_extra")


# -- what one call to the agent did ---------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class AgentRun:
    """What one call to an agent returned, and the runs made during that call.

    ``result`` speaks for itself when it can. When it says nothing, because a
    runner returned only the text, the tool calls, tokens and cost are those of
    the runs ``inside`` it. So they are for a workflow, whatever its last step
    returned: that says nothing about the other steps.

    A step may pass on a result it was given, or add to it, as with a LangGraph
    state. What it was given counts for the run that made it, so ``new`` is the
    result without that (``None``: nothing was taken out).
    """

    result: Any
    inside: Sequence[AgentRun] = ()
    is_workflow: bool = False
    new: Any = None

    @property
    def own(self) -> Any:
        """What the result shows of this run itself."""
        return self.result if self.new is None else self.new

    @cached_property
    def trajectory(self) -> Trajectory | None:
        """The tool calls made, in order, or ``None`` when a result does not say."""
        own = read_trajectory(self.own)
        if own.incomplete:
            return None
        if own.recorded and not self.is_last_of_several:
            return own.build()
        if not self.inside:
            return None
        parts = [run.trajectory for run in self.inside]
        known = [part for part in parts if part is not None]
        return joined(known) if len(known) == len(parts) else None

    def usage(self) -> dict[str, float] | None:
        """Tokens and cost as the result reports them, else the sum over the runs inside."""
        own = None if self.is_last_of_several else extract_usage(self.own)
        if own is not None or not self.inside:
            return own
        return summed_usage([run.usage() for run in self.inside])

    @property
    def is_last_of_several(self) -> bool:
        """Whether ``result`` was only passed on from one of the runs inside."""
        return bool(self.inside) and (
            self.is_workflow or any(run.result is self.result for run in self.inside)
        )


def summed_usage(parts: Sequence[dict[str, float] | None]) -> dict[str, float] | None:
    """What several runs used together.

    ``cost_usd`` is there only if each of them says what it cost. The sum of the
    known ones is ``partial_cost_usd`` otherwise: it counts towards a run budget,
    and nothing takes it for the whole.
    """
    total: dict[str, float] = {}
    for part in parts:
        merge_usage(total, part or {})
    if any("cost_usd" not in (part or {}) for part in parts):
        known = total.pop("cost_usd", 0.0)
        merge_usage(total, {"partial_cost_usd": known} if known else {})
    return total or None


def joined(parts: Sequence[Trajectory]) -> Trajectory:
    """Several runs' trajectories as one. The steps are unknown if any run's are."""
    steps = [part.steps for part in parts]
    return Trajectory(
        [call for part in parts for call in part.tool_calls],
        None if None in steps else sum(step or 0 for step in steps),
    )


# -- what a step's result adds to what it was given -----------------------------

#: Where a result keeps what its run did and used.
_RUN_PARTS = ("tool_calls", "messages", "events", "usage")
#: What a result adds when a step only passed on what it was given.
_NOTHING: dict[str, Any] = {}
#: How deep a step's input is searched for the messages, calls and usage in it.
_GIVEN_DEPTH = 8
#: Whose message comes last in a prompt.
_ASKERS = frozenset({"user", "human", "system", "developer"})


def run_parts(result: Any) -> dict[str, Any]:
    """The lists of calls and messages in a result, and its usage, by the name each has there."""
    parts = {name: get(result, name) for name in _RUN_PARTS}
    history = get(result, "all_messages")
    if callable(history):  # Pydantic AI
        with suppress(Exception):
            parts["messages"] = history()
    lists = {name: part for name, part in parts.items() if is_sequence(part)}
    return lists if parts["usage"] is None else {**lists, "usage": parts["usage"]}


def held(value: Any) -> dict[int, Any]:
    """The objects in a step's input that an earlier run may have made, by their ids.

    They are kept with the ids: the id of an object that is gone can be another's.
    """
    found: dict[int, Any] = {}
    layer = [value]
    for _ in range(_GIVEN_DEPTH):
        fresh = {id(each): each for each in layer if not is_scalar(each) and id(each) not in found}
        found.update(fresh)
        layer = [inner for each in fresh.values() for inner in contents(each)]
    return found


def contents(value: Any) -> list[Any]:
    """What a list or a mapping holds, or the parts of a result."""
    if is_sequence(value):
        return list(value)
    return list((value if isinstance(value, Mapping) else run_parts(value)).values())


def added(result: Any, given: Mapping[int, Any]) -> Any:
    """``result`` without the messages, calls and usage that its step was ``given``.

    :data:`_NOTHING` if there are no others. The lists are copies, as a later
    step may add to those of the result.
    """
    parts = {"messages": result} if is_sequence(result) else run_parts(result)
    if not parts or is_harness_result(result):  # which records what it did itself
        return _NOTHING if id(result) in given else result
    left = {name: without(part, given) for name, part in parts.items()}
    if all(part is None for part in left.values()):
        return _NOTHING
    if is_sequence(result):
        return left["messages"]
    if not isinstance(result, Mapping) and all(map(same_size, left.values(), parts.values())):
        return result
    none = {name: {"cost_usd": 0.0} if name == "usage" else [] for name in parts}
    new = {name: none[name] if part is None else part for name, part in left.items()}
    return {**(result if isinstance(result, Mapping) else {}), **new}


def without(part: Any, given: Mapping[int, Any]) -> Any:
    """One part of a result without what was ``given``, or ``None`` if it adds nothing to that."""
    if not is_sequence(part):
        return None if id(part) in given else part
    left = [each for each in part if id(each) not in given]
    return left if left or (not part and id(part) not in given) else None


def same_size(left: Any, part: Any) -> bool:
    return left is part or (is_sequence(left) and len(left) == len(part))


def is_prompt(result: Any) -> bool:
    """Whether a result is messages that end on a question, with no tool call in them."""
    messages = result if is_sequence(result) else get(result, "messages")
    if not is_sequence(messages) or not messages:
        return False
    role = get(messages[-1], "role") or get(messages[-1], "type")
    role = getattr(role, "value", role)
    if not isinstance(role, str) or role not in _ASKERS:
        return False
    return not read_trajectory(result).calls


def shows_a_run(result: Any) -> bool:
    """Whether a result has a model's reply, a list of tool calls or usage in it."""
    try:
        told = read_trajectory(result)
    except Exception:  # an object that does not let itself be read: what ran is not known
        return True
    return told.recorded or told.incomplete or extract_usage(result) is not None


# -- keeping the runs made during a call ----------------------------------------

#: The runs made so far in the call being recorded; ``None`` when nobody is recording.
_RUNS: contextvars.ContextVar[list[AgentRun] | None] = contextvars.ContextVar(
    "adapt_eval_runs", default=None
)


@contextmanager
def recording_runs() -> Iterator[list[AgentRun]]:
    """Collect the runs that :func:`record_run` makes inside the block, as they finish.

    The list is shared with threads and tasks that copy this context.
    """
    runs: list[AgentRun] = []
    token = _RUNS.set(runs)
    try:
        yield runs
    finally:
        _RUNS.reset(token)


def note_runs(runs: Sequence[AgentRun]) -> None:
    """Add finished runs to the call being recorded, if one is."""
    current = _RUNS.get()
    if current is not None:
        current.extend(runs)


def record_run(run: Callable[[Any], Any], input_data: Any, *, is_agent: bool = True) -> Any:
    """``run(input_data)``, kept for the harness when one is scoring the call.

    For a runner whose result is about to be reduced to its text: the harness
    still reads the tool calls, tokens and cost from the result itself. A plain
    function (``is_agent=False``) is passed over, unless its result shows that a
    model ran or an agent ran inside it. So is a step that only passes on what
    it was given.
    """
    if _RUNS.get() is None:
        return run(input_data)
    given = held(input_data)  # before the call, which may add to it
    with recording_runs() as inside:
        result = run(input_data)
    new = added(result, given)
    if not is_agent and is_prompt(new):
        new = _NOTHING  # its replies are earlier ones, or examples
    passed_on = new is _NOTHING and shows_a_run(result)
    if inside or shows_a_run(new) or (is_agent and not passed_on):
        note_runs([AgentRun(result, tuple(inside), new=new)])
    return result


def record_workflow(run: Callable[[Any], Any], input_data: Any) -> Any:
    """``run(input_data)``, kept as the sum of the runs its steps recorded, if any did."""
    if _RUNS.get() is None:
        return run(input_data)
    with recording_runs() as inside:
        result = run(input_data)
    if inside:
        note_runs([AgentRun(result, tuple(inside), is_workflow=True)])
    return result


#: The run being scored; a ContextVar, so concurrent rows each see their own.
_SCORED: contextvars.ContextVar[AgentRun | None] = contextvars.ContextVar(
    "adapt_eval_scored_run", default=None
)


@contextmanager
def scoring_run(run: AgentRun) -> Iterator[None]:
    """Make ``run`` the one trajectory metrics read while scoring one row."""
    token = _SCORED.set(run)
    try:
        yield
    finally:
        _SCORED.reset(token)


@contextmanager
def scoring_raw_output(raw: Any) -> Iterator[None]:
    """:func:`scoring_run`, for a caller that has only the result."""
    run = _SCORED.get()
    if run is None or run.result is not raw:
        run = AgentRun(raw)
    with scoring_run(run):
        yield


def known_trajectory(output: Any) -> Trajectory:
    """The trajectory for ``output``: the row's own run when scoring in a harness.

    A :class:`Trajectory` passed in is used as-is. Inside a harness the row's
    raw result wins over ``output``, because ``output`` has usually been
    flattened to text by the time a metric sees it.

    Raises:
        ValueError: The result does not say which tools were called. Reading
            that as "none" would pass every check that forbids or limits them.
    """
    if isinstance(output, Trajectory):
        return output
    run = _SCORED.get() or AgentRun(output)
    if run.trajectory is None:
        raise ValueError(
            f"the agent's result ({type(run.result).__name__}) does not say which tools were "
            "called. Score one that does: most frameworks' own run result, or {'output': ..., "
            "'tool_calls': [{'name': ...}]}, with an empty list when there were none"
        )
    return run.trajectory


def names_of(call: ToolCall) -> tuple[str, ...]:
    """What a check may call a tool call by: its tool's name, and its type if it has one."""
    return (call.name,) if call.type is None else (call.name, call.type)


def raw_result(output: Any) -> Any:
    """The row's raw result when scoring in a harness, else ``output``."""
    run = _SCORED.get()
    return output if run is None else run.result


# -- reading expectations ------------------------------------------------------


def metadata_of(example: Any) -> Mapping[str, Any]:
    meta = getattr(example, "metadata", None)
    return meta if isinstance(meta, Mapping) else {}


def read_expected_tools(example: Any, override: Any, metric: str) -> list[dict[str, Any]]:
    spec = override if override is not None else metadata_of(example).get("expected_tools")
    if spec is None:
        raise ValueError(
            f"{metric}: this row declares no 'expected_tools' and none were passed to the "
            "metric; add expected_tools to the row, or apply the metric only to rows that "
            "declare it (per-row 'check')"
        )
    if isinstance(spec, (str, Mapping)):
        spec = [spec]
    if not isinstance(spec, Sequence):
        raise ValueError(f"{metric}: expected_tools must be a list, got {type(spec).__name__}")
    return [read_expected_tool(item, metric) for item in spec]


def read_expected_tool(item: Any, metric: str) -> dict[str, Any]:
    """One expected tool as ``{"name": ..., "args": ...}``; ``args`` is ``None`` for any."""
    if isinstance(item, str):
        return {"name": item, "args": None}
    if isinstance(item, ToolCall):
        return {"name": item.name, "args": dict(item.arguments)}
    if isinstance(item, Mapping) and isinstance(item.get("name"), str):
        args = item.get("args", item.get("arguments"))
        if args is not None and not isinstance(args, Mapping):
            raise ValueError(f"{metric}: args for {item['name']!r} must be a mapping")
        return {"name": item["name"], "args": None if args is None else dict(args)}
    raise ValueError(f"{metric}: cannot read an expected tool from {item!r}")


# -- argument matching ---------------------------------------------------------


def arg_matches(expected: Any, actual: Any, default_check: Metric) -> bool:
    """Whether one argument value satisfies its expectation.

    ``expected`` may be a plain value -- strings are compared with the metric's
    text check (``exact_match`` by default, so case and edge punctuation do not
    matter), other values by equality with ``True != 1`` -- or a matcher
    mapping naming any built-in text metric::

        {"$check": "contains", "value": "weather"}
        {"$check": "numeric_close", "value": 42, "tolerance": 0.5}
        {"$check": "regex_match", "value": "^paris$"}
    """
    if isinstance(expected, Mapping) and "$check" in expected:
        return matcher_passes(expected, actual)
    if isinstance(expected, Mapping):
        return isinstance(actual, Mapping) and args_subset(expected, actual, default_check)
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            return False
        return all(arg_matches(e, a, default_check) for e, a in zip(expected, actual, strict=True))
    if isinstance(expected, str):
        return isinstance(actual, (str, int, float)) and default_check(str(actual), expected) >= 1.0
    if isinstance(expected, bool) != isinstance(actual, bool):
        return False
    return bool(expected == actual)


def matcher_passes(spec: Mapping[str, Any], actual: Any) -> bool:
    """Whether ``actual`` passes a ``{"$check": ..., "value": ...}`` matcher."""
    params = dict(spec)
    name = params.pop("$check")
    value = params.pop("value", None)
    factory = metric_factory(name)
    if factory is None:
        raise ValueError(f"unknown argument check {name!r}")
    matcher = factory(**params)
    return matcher(text_or_value(actual), value) >= 1.0


def text_or_value(value: Any) -> Any:
    return value if isinstance(value, (str, int, float)) else str(value)


def args_subset(
    expected: Mapping[str, Any] | None, actual: Mapping[str, Any], check: Metric
) -> bool:
    if not expected:
        return True
    return all(k in actual and arg_matches(v, actual[k], check) for k, v in expected.items())


# -- metrics -------------------------------------------------------------------


def tool_called(name: str | None = None, *, min_times: int = 1) -> Metric:
    """1.0 iff the agent called the tool(s).

    With ``name``, that one tool must be called at least ``min_times`` times.
    Without it, every tool in the row's ``expected_tools`` must be called (any
    order; extra calls allowed) and the score is the fraction that were.
    """

    def fn(output: Any, expected: Any, example: Any = None) -> float:
        called = [names_of(call) for call in known_trajectory(output).tool_calls]
        if name is not None:
            return 1.0 if sum(name in names for names in called) >= min_times else 0.0
        wanted = [t["name"] for t in read_expected_tools(example, None, "tool_called")]
        if not wanted:
            return 1.0
        return sum(1 for w in wanted if any(w in names for names in called)) / len(wanted)

    return Metric("tool_called", fn, needs_example=True)


def tools_offered(expected_tools: Sequence[Any] | None = None) -> Metric:
    """The share of the expected tools that the run offered the model.

    For an agent whose tools are chosen for each run (see
    :mod:`adapt_agent.harness.dotfetch`): a tool that was not offered could not
    be called, so this tells a wrong choice of tools from a wrong choice by the
    model, which :func:`tool_called` measures.

    ``expected_tools`` (or the row's) is as for the other metrics, and only its
    names count, each once. A name must be the one the model is offered, as in
    :func:`tool_called`: ``"dotfetch__shop__lookup_order"``, not
    ``"lookup_order"``.

    It does not apply to a row that expects no tools, or to a result that is
    not a harness run's, which does not say what was offered.
    """

    def fn(output: Any, expected: Any, example: Any = None) -> float:
        result = raw_result(output)
        if not is_harness_result(result):
            raise MetricNotApplicable(
                "tools_offered: only a run of a harness agent says which tools were offered"
            )
        if expected_tools is None and metadata_of(example).get("expected_tools") is None:
            raise MetricNotApplicable("tools_offered: this row declares no 'expected_tools'")
        wanted = {t["name"] for t in read_expected_tools(example, expected_tools, "tools_offered")}
        if not wanted:
            raise MetricNotApplicable("tools_offered: this row expects no tools")
        return len(wanted.intersection(result.tools_offered)) / len(wanted)

    return Metric("tools_offered", fn, needs_example=True)


def matched_expectations(
    wanted: Sequence[dict[str, Any]],
    calls: Sequence[ToolCall],
    ok: Callable[[dict[str, Any], ToolCall], bool],
) -> int:
    """The most expectations that can each be given a different satisfying call.

    Taking the first call that satisfies each expectation in turn is wrong when
    expectations overlap: for calls ``search(q="Paris")`` and
    ``search(q="Rome")``, an unconstrained ``search`` expectation listed first
    takes the Paris call and leaves the ``q="Paris"`` expectation with nothing,
    though assigning them the other way round satisfies both. This finds a
    maximum matching instead (augmenting paths), so a valid trajectory is never
    marked down for the order its expectations were written in.
    """
    compatible = [[i for i, call in enumerate(calls) if ok(spec, call)] for spec in wanted]
    owner: dict[int, int] = {}  # call index -> expectation index holding it

    def assign(spec_index: int, seen: set[int]) -> bool:
        for call_index in compatible[spec_index]:
            if call_index in seen:
                continue
            seen.add(call_index)
            if call_index not in owner or assign(owner[call_index], seen):
                owner[call_index] = spec_index
                return True
        return False

    return sum(1 for spec_index in range(len(wanted)) if assign(spec_index, set()))


def tool_call_args_match(
    expected_tools: Sequence[Any] | None = None, *, check: str = "exact_match"
) -> Metric:
    """Fraction of expected calls made with (at least) the expected arguments.

    Each expected ``{"name": ..., "args": {...}}`` is matched against the
    agent's calls to that tool: the expected arguments must be a *subset* of
    some call's arguments (extra arguments are fine), each value compared with
    the ``check`` text metric for strings, equality otherwise, or an explicit
    ``{"$check": "...", "value": ...}`` matcher. Each actual call satisfies at
    most one expectation, so two expected identical calls need two real ones.
    """
    text_check = get_metric(check)

    def fn(output: Any, expected: Any, example: Any = None) -> float:
        wanted = read_expected_tools(example, expected_tools, "tool_call_args_match")
        if not wanted:
            return 1.0
        calls = list(known_trajectory(output).tool_calls)

        def ok(spec: dict[str, Any], call: ToolCall) -> bool:
            return spec["name"] in names_of(call) and args_subset(
                spec["args"], call.arguments, text_check
            )

        return matched_expectations(wanted, calls, ok) / len(wanted)

    return Metric("tool_call_args_match", fn, needs_example=True)


def tool_sequence(
    expected_tools: Sequence[Any] | None = None,
    *,
    mode: str = "in_order",
    check_args: bool = False,
    check: str = "exact_match",
) -> Metric:
    """1.0 iff the agent's tool calls match the expected sequence under ``mode``.

    Modes:

    * ``"exact"`` -- the calls are exactly the expected list, in order, nothing
      else.
    * ``"in_order"`` (default) -- the expected calls appear in this order;
      other calls may be interleaved.
    * ``"any_order"`` -- every expected call appears (as a multiset); order and
      extra calls do not matter.
    * ``"no_extra"`` -- every expected call appears, in any order, and no call
      outside the expected set was made.

    With ``check_args=True`` a call only counts as an expected one when its
    arguments satisfy the expectation's ``args`` (as in
    :func:`tool_call_args_match`); otherwise only names are compared.

    A harness code interpreter's own call is compared only if the expected list
    names it. What its code did is in the calls that follow, so a run that makes
    them from code and one that makes them directly match the same list.
    """
    if mode not in _SEQUENCE_MODES:
        raise ValueError(f"mode must be one of {_SEQUENCE_MODES}, got {mode!r}")
    text_check = get_metric(check)

    def fn(output: Any, expected: Any, example: Any = None) -> float:
        wanted = read_expected_tools(example, expected_tools, "tool_sequence")
        calls = without_code(known_trajectory(output).tool_calls, {each["name"] for each in wanted})

        def ok(spec: dict[str, Any], call: ToolCall) -> bool:
            if spec["name"] not in names_of(call):
                return False
            return not check_args or args_subset(spec["args"], call.arguments, text_check)

        return 1.0 if sequence_matches(mode, wanted, calls, ok) else 0.0

    return Metric("tool_sequence", fn, needs_example=True)


def without_code(calls: Sequence[ToolCall], named: set[str]) -> list[ToolCall]:
    """``calls`` less those that only ran code, unless ``named`` names them."""
    return [
        call for call in calls if call.type != CODE_CALL or not named.isdisjoint(names_of(call))
    ]


def sequence_matches(
    mode: str,
    wanted: Sequence[dict[str, Any]],
    calls: Sequence[ToolCall],
    ok: Callable[[dict[str, Any], ToolCall], bool],
) -> bool:
    """Whether ``calls`` satisfy ``wanted`` under a :func:`tool_sequence` ``mode``."""
    if mode == "exact":
        return len(calls) == len(wanted) and all(
            ok(s, c) for s, c in zip(wanted, calls, strict=True)
        )
    if mode == "in_order":
        position = 0
        for call in calls:
            if position < len(wanted) and ok(wanted[position], call):
                position += 1
        return position == len(wanted)
    if matched_expectations(wanted, calls, ok) < len(wanted):
        return False
    if mode == "no_extra":
        allowed = {s["name"] for s in wanted}
        return all(allowed.intersection(names_of(call)) for call in calls)
    return True


def no_forbidden_tools(forbidden: Sequence[str] | None = None) -> Metric:
    """1.0 iff no forbidden tool was called.

    ``forbidden`` (or the row's ``forbidden_tools``) lists names or glob
    patterns -- ``"delete_*"`` forbids every tool starting with ``delete_``.
    """

    def fn(output: Any, expected: Any, example: Any = None) -> float:
        patterns = (
            forbidden if forbidden is not None else metadata_of(example).get("forbidden_tools")
        )
        if patterns is None:
            raise ValueError(
                "no_forbidden_tools: this row declares no 'forbidden_tools' and none were "
                "passed to the metric"
            )
        if isinstance(patterns, str):
            patterns = [patterns]
        names = [name for call in known_trajectory(output).tool_calls for name in names_of(call)]
        hit = any(fnmatch.fnmatchcase(n, p) for n in names for p in patterns)
        return 0.0 if hit else 1.0

    return Metric("no_forbidden_tools", fn, needs_example=True)


def tool_call_budget(max_calls: int | None = None, *, max_steps: int | None = None) -> Metric:
    """1.0 iff the run stayed within its tool-call and/or step budget.

    ``max_calls`` / ``max_steps`` (or the row's ``max_tool_calls`` /
    ``max_steps``). A step is one model response; when the result does not
    expose its step count the row is an error rather than a guess.
    """

    def fn(output: Any, expected: Any, example: Any = None) -> float:
        meta = metadata_of(example)
        calls_cap = max_calls if max_calls is not None else meta.get("max_tool_calls")
        steps_cap = max_steps if max_steps is not None else meta.get("max_steps")
        if calls_cap is None and steps_cap is None:
            raise ValueError(
                "tool_call_budget: no budget -- pass max_calls/max_steps or declare "
                "max_tool_calls/max_steps on the row"
            )
        trajectory = known_trajectory(output)
        if calls_cap is not None and len(trajectory.tool_calls) > int(calls_cap):
            return 0.0
        if steps_cap is not None:
            if trajectory.steps is None:
                raise ValueError(
                    "tool_call_budget: this result does not expose a step count; budget "
                    "tool calls with max_tool_calls instead"
                )
            if trajectory.steps > int(steps_cap):
                return 0.0
        return 1.0

    return Metric("tool_call_budget", fn, needs_example=True)


#: Trajectory metrics by name, for datasets, configs and the CLI.
TRAJECTORY_METRICS: dict[str, Callable[..., Metric]] = {
    "tool_called": tool_called,
    "tool_call_args_match": tool_call_args_match,
    "tool_sequence": tool_sequence,
    "no_forbidden_tools": no_forbidden_tools,
    "tool_call_budget": tool_call_budget,
    "tools_offered": tools_offered,
}

# Registered so a row's "check" and get_metric can find them by name.
for _name, _factory in TRAJECTORY_METRICS.items():
    register_metric(_name, _factory)


__all__ = [
    "TRAJECTORY_METRICS",
    "AgentRun",
    "ToolCall",
    "Trajectory",
    "extract_trajectory",
    "known_trajectory",
    "no_forbidden_tools",
    "scoring_raw_output",
    "tool_call_args_match",
    "tool_call_budget",
    "tool_called",
    "tool_sequence",
    "tools_offered",
]
