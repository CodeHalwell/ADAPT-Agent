"""M7: a composition as one optimisation target.

``composition.optimize``, the ``tuned=`` option of the runners, a composition
as a component of :class:`~adapt_agent.optimization.workflow.AgentWorkflow`,
and what evaluation and the search do with a run that paused for a person.

Every test runs offline on a :class:`ScriptedProvider`. The researcher looks
an order up only when its system prompt tells it to, so a search over the
pipeline has one change worth finding, in one step.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from adapt_agent.exceptions import ConfigApplyError
from adapt_agent.harness import (
    Agent,
    Budget,
    Composition,
    MemoryStore,
    RunContext,
    RunLog,
    ScriptedProvider,
    handoff,
    parallel,
    sequence,
    tool,
)
from adapt_agent.harness.composition import loop
from adapt_agent.harness.testing import call_tool, reply, tool_calls
from adapt_agent.harness.tuning import TuningReport, tuning_target, worker_factory
from adapt_agent.optimization import AgentWorkflow, evaluate_agent
from adapt_agent.optimization.dataset import GoldenDataset
from adapt_agent.optimization.evaluation import (
    EvaluationHarness,
    RunPausedError,
    require_finished,
)
from adapt_agent.optimization.introspection import detect
from adapt_agent.optimization.metrics import exact_match
from adapt_agent.optimization.optimizers import make_default_optimizer
from adapt_agent.optimization.pricing import clear_model_prices, set_model_prices
from adapt_agent.optimization.retry import RetryPolicy
from adapt_agent.optimization.target import wrap

# -- shared pieces ---------------------------------------------------------------------------

ORDERS = {
    "1040": "shipped",
    "1041": "delayed",
    "1042": "delivered",
    "1043": "lost",
    "1044": "packed",
    "1045": "returned",
    "1046": "shipped",
    "1047": "cancelled",
}

PROMPT = "Find the order's status."
LOOK = "Find the order's status. Always look the order up."


@tool
def lookup_order(order_id: str) -> dict:
    """The status of an order."""
    return {"order_id": order_id, "status": ORDERS[order_id]}


def research(request: Any) -> Any:
    """Looks the order up only when told to; otherwise guesses."""
    last = request.messages[-1]
    if last.tool_results:
        order = json.loads(last.tool_results[0].content)
        return reply(f"{order['order_id']}: {order['status']}")
    order_id = re.search(r"\d{4}", last.text).group()
    if "look the order up" in (request.system or "") and "lookup_order" in request.tool_names:
        return tool_calls(("lookup_order", {"order_id": order_id}))
    return reply(f"{order_id}: on its way")


def write(request: Any) -> Any:
    order_id, status = request.messages[-1].text.split(": ")
    return reply(f"Order {order_id} is {status}.")


def make_pipeline(*, tools: list[Any] | None = None, **kw: Any) -> tuple[Composition, Agent, Agent]:
    """researcher -> writer, with ``LOOK`` the researcher's one prompt candidate."""
    researcher = Agent(
        name="researcher",
        model=ScriptedProvider(research),
        system_prompt=PROMPT,
        system_prompt_candidates=[LOOK],
        tools=tools or [lookup_order],
        run_log=kw.pop("research_log", None),
        checkpoints=kw.pop("research_store", None),
    )
    writer = Agent(
        name="writer",
        model=ScriptedProvider(write),
        run_log=kw.pop("write_log", None),
        budget=kw.pop("writer_budget", None),
    )
    return sequence(researcher, writer, name="pipeline", **kw), researcher, writer


def make_rows(orders: list[str] | None = None) -> list[dict[str, Any]]:
    return [
        {"input": f"Where is order {n}?", "expected": f"Order {n} is {ORDERS[n]}."}
        for n in (orders or list(ORDERS))
    ]


def lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def polish_once(request: Any) -> Any:
    """One round of a loop: adds a ``+``."""
    return reply(request.messages[-1].text + "+")


@pytest.fixture
def no_prices() -> Iterator[None]:
    clear_model_prices()
    yield
    clear_model_prices()


# -- one call tunes the whole composition ----------------------------------------------------


def test_a_composition_is_tuned_in_one_call_and_its_step_prompt_kept(tmp_path: Path) -> None:
    pipeline, researcher, writer = make_pipeline()
    out = tmp_path / "tuned.yaml"
    report = pipeline.optimize(make_rows(), metrics=["exact_match"], out=out, max_evals=20)

    assert isinstance(report, TuningReport)
    assert report.agent == "pipeline" and report.kind == "sequence"
    assert report.result.baseline_score == 0.0 and report.result.best_score == 1.0
    assert report.improved and report.result.significant
    assert report.best_config == {"researcher.system_prompt": LOOK}
    assert report.config == {"researcher": {"system_prompt": LOOK}}
    assert report.path == str(out)
    written = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert written["researcher"] == {"system_prompt": LOOK}
    assert "writer" not in written
    assert "baseline_fingerprint" in written["_provenance"]
    # Left with what was kept, on the step agent itself.
    assert researcher.system_prompt == LOOK and writer.system_prompt == ""
    assert pipeline.run("Where is order 1043?").output == "Order 1043 is lost."
    text = str(report)
    assert text.startswith("Tuning report for sequence 'pipeline'")
    assert "kept: researcher.system_prompt" in text
    assert report.to_dict()["kind"] == "sequence"


def test_a_loops_rounds_are_tuned_with_its_steps() -> None:
    writer = Agent(name="writer", model=ScriptedProvider(polish_once))
    polish = loop(writer, max_iterations=2, name="polish")
    rows = [{"input": f"draft {i}", "expected": f"draft {i}+++"} for i in range(8)]
    report = polish.optimize(rows, metrics=["exact_match"], max_evals=20)
    assert report.kind == "loop"
    assert report.best_config == {"polish.max_iterations": 3}
    assert polish.max_iterations == 3


def test_the_parameters_are_named_by_step() -> None:
    pipeline, _, _ = make_pipeline()
    names = [p.name for p in tuning_target(pipeline).parameters]
    assert names == [p.name for p in pipeline.parameters()]
    assert {"researcher.system_prompt", "writer.system_prompt", "writer.model"} <= set(names)
    assert all(name.startswith(("researcher.", "writer.")) for name in names)

    writer = Agent(name="writer", model=ScriptedProvider(polish_once))
    names = [
        p.name for p in tuning_target(loop(writer, max_iterations=2, name="polish")).parameters
    ]
    assert {"writer.system_prompt", "polish.max_iterations", "polish.exit_loop.description"} <= set(
        names
    )

    triage = Agent(name="triage", model=ScriptedProvider([]))
    billing = Agent(name="billing", model=ScriptedProvider([]))
    desk = handoff(triage, to=[billing], name="desk")
    names = [p.name for p in tuning_target(desk).parameters]
    assert {"triage.system_prompt", "billing.system_prompt"} <= set(names)
    assert "desk.transfer_to_billing.description" in names

    # The search is over those names: every one is in its baseline.
    report = desk.optimize([{"input": "hi", "expected": "x"}] * 4, metrics=["exact_match"])
    assert set(report.result.baseline_config) == set(names)


def test_max_cost_needs_a_price_for_every_steps_model(no_prices: None) -> None:
    set_model_prices({"scripted": (1.0, 2.0)})
    pipeline, _, writer = make_pipeline()
    writer.model_candidates = ["unpriced-model"]
    with pytest.raises(ValueError, match="composition 'pipeline'.*unpriced-model"):
        pipeline.optimize(make_rows(), metrics=["exact_match"], max_cost=1.0)


# -- the search's runs -----------------------------------------------------------------------


def test_the_searchs_runs_are_kept_out_of_every_run_log(tmp_path: Path) -> None:
    research_log, write_log = tmp_path / "research.jsonl", tmp_path / "write.jsonl"
    store = MemoryStore()
    pipeline, researcher, writer = make_pipeline(
        research_log=RunLog(research_log), write_log=RunLog(write_log), research_store=store
    )
    kept = researcher.run_log, writer.run_log
    pipeline.run("Where is order 1040?")
    assert len(lines(research_log)) == 1 and len(lines(write_log)) == 1

    # The composition's own checkpoint store is set aside too.
    own = MemoryStore()
    pipeline.checkpoints = own
    during: list[tuple[Any, ...]] = []

    def look(trial: Any) -> None:
        during.append((researcher.run_log, writer.run_log, researcher.checkpoints, own_now()))

    def own_now() -> Any:
        return pipeline.checkpoints

    report = pipeline.optimize(make_rows(), metrics=["exact_match"], max_evals=20, on_trial=look)
    assert report.improved
    assert during and all(seen == (None, None, None, None) for seen in during)
    assert own_now() is own and own.keys() == []
    assert len(lines(research_log)) == 1 and len(lines(write_log)) == 1  # none of the search's
    assert (researcher.run_log, writer.run_log) == kept and researcher.checkpoints is store
    pipeline.run("Where is order 1041?")
    assert len(lines(research_log)) == 2 and len(lines(write_log)) == 2

    def stop(trial: Any) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        pipeline.optimize(make_rows(), metrics=["exact_match"], max_evals=20, on_trial=stop)
    # Put back however the search ends.
    assert (researcher.run_log, writer.run_log) == kept and researcher.checkpoints is store


class _Secret:
    """Dependencies whose text must never reach a record."""

    def __repr__(self) -> str:
        return "SECRET-DEPS-7f3a"

    __str__ = __repr__


def test_deps_reach_every_step_of_every_run_and_factory_copies_log_nothing(
    tmp_path: Path,
) -> None:
    secret, seen = _Secret(), []
    log = tmp_path / "runs.jsonl"

    @tool
    def lookup_order(ctx: RunContext[_Secret], order_id: str) -> dict:
        """The status of an order."""
        seen.append(ctx.deps is secret)
        return {"order_id": order_id, "status": ORDERS[order_id]}

    built: list[tuple[Agent, Agent]] = []

    def build() -> Composition:
        made, researcher, writer = make_pipeline(
            tools=[lookup_order], research_log=RunLog(log), write_log=RunLog(log)
        )
        researcher.system_prompt = LOOK  # every run calls the tool
        built.append((researcher, writer))
        return made

    pipeline = build()
    out = tmp_path / "tuned.yaml"
    report = pipeline.optimize(
        make_rows(),
        metrics=["exact_match"],
        deps=secret,
        out=out,
        max_evals=20,
        agent_factory=build,
        candidate_workers=2,
    )
    assert report.result.baseline_score == 1.0
    assert len(seen) > len(ORDERS) and all(seen)
    # The copies agent_factory built ran too, with the deps, and logged nothing.
    assert len(built) == 3
    assert all(r.provider.requests and w.provider.requests for r, w in built[1:])
    assert lines(log) == []
    for text in (out.read_text(encoding="utf-8"), json.dumps(report.to_dict(), default=repr)):
        assert "SECRET-DEPS" not in text

    # A factory must build a composition like the one tuned.
    with pytest.raises(TypeError, match="harness composition, not Agent"):
        worker_factory(lambda: built[0][0], None, like=pipeline)()


# -- tuned= ----------------------------------------------------------------------------------


def tuned_file(tmp_path: Path) -> Path:
    out = tmp_path / "tuned.yaml"
    assert (
        make_pipeline()[0]
        .optimize(make_rows(), metrics=["exact_match"], out=out, max_evals=20)
        .improved
    )
    return out


def test_a_tuned_config_is_applied_when_the_composition_is_built(tmp_path: Path) -> None:
    out = tuned_file(tmp_path)
    researcher = Agent(
        name="researcher",
        model=ScriptedProvider(research),
        system_prompt=PROMPT,
        tools=[lookup_order],
    )
    writer = Agent(name="writer", model=ScriptedProvider(write))
    pipeline = sequence(researcher, writer, name="pipeline", tuned=out)
    assert researcher.system_prompt == LOOK
    assert pipeline.tuned_config == {"researcher.system_prompt": LOOK}
    assert pipeline.tuned_config.provenance["baseline_fingerprint"]
    assert pipeline.run("Where is order 1047?").output == "Order 1047 is cancelled."
    assert sequence(Agent(name="a", model=ScriptedProvider([])), name="p").tuned_config is None


def test_each_runner_applies_a_tuned_config_to_its_steps_and_itself(tmp_path: Path) -> None:
    path = tmp_path / "tuned.yaml"
    path.write_text(
        "polish:\n  max_iterations: 3\n  exit_loop.description: Stop when it reads well.\n"
        "writer:\n  system_prompt: Polish the text.\n",
        encoding="utf-8",
    )
    writer = Agent(name="writer", model=ScriptedProvider(polish_once))
    polish = loop(writer, max_iterations=2, name="polish", tuned=path)
    assert polish.max_iterations == 3 and writer.system_prompt == "Polish the text."
    assert polish.run("draft").output == "draft+++"

    path.write_text("desk:\n  transfer_to_billing.description: Money matters.\n", encoding="utf-8")
    triage = Agent(name="triage", model=ScriptedProvider([reply("Hello.")]))
    billing = Agent(name="billing", model=ScriptedProvider([]))
    handoff(triage, to=[billing], name="desk", tuned=path).run("hi")
    (spec,) = [s for s in triage.provider.requests[0].tools if s.name == "transfer_to_billing"]
    assert spec.description == "Money matters."

    path.write_text("a:\n  system_prompt: Be brief.\n", encoding="utf-8")
    a = Agent(name="a", model=ScriptedProvider([]))
    b = Agent(name="b", model=ScriptedProvider([]))
    parallel(a, b, name="both", tuned=path)
    assert a.system_prompt == "Be brief."


@pytest.mark.parametrize(
    ("text", "match"),
    [
        # A config tuned for another composition, or for an agent on its own.
        ("billing:\n  system_prompt: Hello.\n", "billing.system_prompt"),
        ("support:\n  system_prompt: Hello.\n", "support.system_prompt"),
        # A misspelt name, the composition's own or a step's.
        ("pipeline:\n  max_iterations: 3\n", "pipeline.max_iterations"),
        ("writer:\n  temprature: 0.2\n", "writer.temprature"),
        # A value out of bounds.
        ("writer:\n  max_turns: 999\n", "writer.max_turns"),
        # Nothing is half-applied: a good key beside a bad one is not written either.
        ("researcher:\n  system_prompt: New.\nwriter:\n  max_turns: 999\n", "writer.max_turns"),
    ],
)
def test_applying_a_tuned_config_is_strict(tmp_path: Path, text: str, match: str) -> None:
    path = tmp_path / "hand.yaml"
    path.write_text(text, encoding="utf-8")
    researcher = Agent(name="researcher", model=ScriptedProvider([]), system_prompt=PROMPT)
    writer = Agent(name="writer", model=ScriptedProvider([]))
    with pytest.raises(ConfigApplyError, match=re.escape(match)):
        sequence(researcher, writer, name="pipeline", tuned=path)
    assert researcher.system_prompt == PROMPT and writer.max_turns == 10


def test_a_loops_rounds_out_of_bounds_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "hand.yaml"
    writer = Agent(name="writer", model=ScriptedProvider([]))
    for rounds in (0, 999):
        path.write_text(f"polish:\n  max_iterations: {rounds}\n", encoding="utf-8")
        with pytest.raises(ConfigApplyError, match="polish.max_iterations"):
            loop(writer, max_iterations=2, name="polish", tuned=path)


def test_a_drifted_config_warns_and_is_still_applied(tmp_path: Path) -> None:
    out = tuned_file(tmp_path)
    researcher = Agent(
        name="researcher",
        model=ScriptedProvider(research),
        system_prompt="Another prompt.",
        tools=[lookup_order],
    )
    writer = Agent(name="writer", model=ScriptedProvider(write))
    with pytest.warns(UserWarning, match=r"different baseline"):
        sequence(researcher, writer, name="pipeline", tuned=out)
    assert researcher.system_prompt == LOOK  # applied, and not silently


def test_a_tuned_step_model_needs_a_price_under_a_cost_budget(
    tmp_path: Path, no_prices: None
) -> None:
    set_model_prices({"scripted": (1.0, 2.0)})
    path = tmp_path / "tuned.yaml"
    path.write_text("writer:\n  model: unpriced-model\n", encoding="utf-8")
    pipeline, _, writer = make_pipeline(tuned=path)  # no budget, no price needed
    assert writer.model_id == "unpriced-model"

    # Under the composition's budget, or under a step agent's own.
    for budget, own in ((Budget(cost=1.0), None), (None, Budget(cost=1.0))):
        researcher = Agent(name="researcher", model=ScriptedProvider([]))
        writer = Agent(name="writer", model=ScriptedProvider([]), budget=own)
        with pytest.raises(ValueError, match="no price is known for model 'unpriced-model'"):
            sequence(researcher, writer, name="pipeline", budget=budget, tuned=path)
        # Taken back off: no call is ever made at an unknown cost.
        assert writer.model_id == "scripted"


# -- AgentWorkflow ---------------------------------------------------------------------------


def test_agentworkflow_takes_a_composition_as_one_component() -> None:
    pipeline, researcher, _ = make_pipeline()
    assert detect(pipeline) == "adapt_harness"
    workflow = AgentWorkflow({"pipeline": pipeline, "shout": str.upper})
    target = workflow.sequence("pipeline", "shout")
    names = {p.name for p in target.parameters}
    # Prefixed by the component name, as an agent's are; the composition's
    # own names already start with it, keyed by its own name.
    assert {"pipeline.researcher.system_prompt", "pipeline.writer.system_prompt"} <= names
    assert all(name.startswith(("pipeline.researcher.", "pipeline.writer.")) for name in names)
    assert {p.component for p in target.parameters} == {"pipeline"}

    target.apply({"pipeline.researcher.system_prompt": LOOK})
    assert researcher.system_prompt == LOOK
    assert target.run("Where is order 1043?") == "ORDER 1043 IS LOST."

    writer = Agent(name="writer", model=ScriptedProvider(polish_once))
    polish = loop(writer, max_iterations=2, name="polish")
    names = {p.name for p in AgentWorkflow({"polish": polish}).sequence("polish").parameters}
    assert {"polish.max_iterations", "polish.writer.system_prompt"} <= names
    names = {p.name for p in AgentWorkflow({"answer": polish}).sequence("answer").parameters}
    assert {"answer.polish.max_iterations", "answer.writer.system_prompt"} <= names


def test_a_workflow_with_a_composition_is_tuned_as_one_target() -> None:
    pipeline, researcher, _ = make_pipeline()
    target = AgentWorkflow({"pipeline": pipeline, "shout": str.upper}).sequence("pipeline", "shout")
    rows = [{**row, "expected": row["expected"].upper()} for row in make_rows()]
    optimizer = make_default_optimizer(EvaluationHarness([exact_match()]), max_evals=20)
    result = optimizer.optimize(target, GoldenDataset.from_list(rows))
    assert result.baseline_score == 0.0 and result.best_score == 1.0
    assert result.best_config == {"pipeline.researcher.system_prompt": LOOK}
    assert researcher.system_prompt == LOOK


def test_the_cli_finds_a_composition_as_it_finds_an_agent() -> None:
    pipeline, researcher, _ = make_pipeline()
    target = wrap(pipeline)
    names = {p.name for p in target.parameters}
    assert {"agent.researcher.system_prompt", "agent.writer.system_prompt"} <= names
    target.apply({"agent.researcher.system_prompt": LOOK})
    assert researcher.system_prompt == LOOK


# -- paused runs -----------------------------------------------------------------------------


@tool(deferred=True)
def refund(order_id: str) -> str:
    """Refund an order (a person does it)."""
    raise AssertionError("a deferred tool is never run by the harness")


def refunds(request: Any) -> Any:
    if request.messages[-1].tool_results:
        return reply("Refunded.")
    return tool_calls(("refund", {"order_id": "1040"}))


def desk(**kw: Any) -> Agent:
    return Agent(name="desk", model=ScriptedProvider(refunds), tools=[refund], **kw)


def quiet(output: Any, expected: Any) -> float:
    """Scores an empty answer 1.0: what a paused run would get, were it scored."""
    return 0.0 if "password" in str(output) else 1.0


ASKS = [{"input": f"Refund order {n}.", "expected": ""} for n in ORDERS]


def test_a_paused_run_is_a_failed_row_never_a_finished_one() -> None:
    paused = desk().run("Refund order 1040.")
    assert paused.stop_reason == "awaiting_approval" and paused.output == ""

    report = evaluate_agent(desk(), ASKS[:2], metrics=[quiet])
    assert report.n_errors == 2 and report.aggregate["quiet"] == 0.0
    row, _ = report.results
    assert row.error_type == "RunPausedError" and not row.transient and row.attempts == 1
    assert "'desk' paused, waiting on refund" in row.error
    assert "1040" not in row.error  # the tool's name, never its arguments
    assert report.failures()


def test_a_paused_run_is_never_retried_or_excused() -> None:
    """Even under a retry policy that would excuse anything."""
    harness = EvaluationHarness([quiet], retry=RetryPolicy(is_transient=lambda exc: True))
    agent = desk()
    report = harness.evaluate(agent, GoldenDataset.from_list(ASKS[:1]))
    (row,) = report.results
    assert row.error_type == "RunPausedError" and not row.transient and row.attempts == 1
    assert len(agent.provider.requests) == 1  # run once, never resumed or rerun


def test_require_finished_reads_the_class_marker() -> None:
    paused = desk().run("Refund order 1040.")
    with pytest.raises(RunPausedError, match="waiting on refund"):
        require_finished(paused)
    finished = Agent(name="a", model=ScriptedProvider([reply("Done.")])).run("go")
    assert require_finished(finished) is finished
    assert require_finished("plain text") == "plain text"
    # A duck-typed object with the same fields is not a harness result.
    lookalike = type("Lookalike", (), {"stop_reason": "awaiting_approval", "pending": ()})()
    assert require_finished(lookalike) is lookalike
    # A composition's result is a run result: paused, it is refused the same way.
    a = Agent(name="a", model=ScriptedProvider([reply("Done.")]))
    result = sequence(a, name="p").run("go")
    with pytest.raises(RunPausedError, match="'p' paused"):
        require_finished(dataclasses.replace(result, stop_reason="awaiting_approval"))
    # A finished one is scored as before.
    pipeline, researcher, _ = make_pipeline()
    researcher.system_prompt = LOOK
    report = evaluate_agent(pipeline, make_rows(), metrics=["exact_match"])
    assert report.n_errors == 0 and report.aggregate["exact_match"] == 1.0


def test_the_search_scores_paused_runs_as_failed_and_keeps_no_checkpoint() -> None:
    store = MemoryStore()
    agent = desk(checkpoints=store, system_prompt_candidates=["Refund what is asked."])
    report = agent.optimize(ASKS, metrics=[quiet], max_evals=5)
    assert report.result.baseline_score == 0.0 and not report.improved
    # A paused candidate run is not left waiting in the store for a resumer.
    assert store.keys("checkpoints/") == []
    assert agent.checkpoints is store
    # Outside the search, a paused run keeps its checkpoint as before.
    paused = agent.run("Refund order 1040.")
    assert store.keys("checkpoints/") == [f"checkpoints/{paused.run_id}"]


def test_a_factory_copy_keeps_no_checkpoint_either() -> None:
    stores: list[MemoryStore] = []

    def build() -> Agent:
        stores.append(MemoryStore())
        return desk(checkpoints=stores[-1], system_prompt_candidates=["Refund what is asked."])

    build().optimize(ASKS, metrics=[quiet], max_evals=5, agent_factory=build, candidate_workers=2)
    assert len(stores) > 1 and all(store.keys("checkpoints/") == [] for store in stores)


def test_a_workflow_step_that_pauses_fails_its_row() -> None:
    """The step's text extractor would flatten a paused run to ``""``."""
    target = AgentWorkflow({"desk": desk()}).sequence("desk")
    with pytest.raises(RunPausedError):
        target.run("Refund order 1040.")
    report = evaluate_agent(target, ASKS[:2], metrics=[quiet])
    assert report.n_errors == 2 and report.aggregate["quiet"] == 0.0
    assert {row.error_type for row in report.results} == {"RunPausedError"}


def test_a_handoff_is_tuned_through_its_transfer() -> None:
    """A transfer, scripted: the search's runs go through the handoff's control tool."""

    def triage_turn(request: Any) -> Any:
        if "send refunds to billing" in (request.system or ""):
            return tool_calls(call_tool("transfer_to_billing"))
        return reply("No idea.")

    triage = Agent(
        name="triage",
        model=ScriptedProvider(triage_turn),
        system_prompt="Answer.",
        system_prompt_candidates=["Answer, and send refunds to billing."],
    )
    billing = Agent(name="billing", model=ScriptedProvider(lambda r: reply("Refunded.")))
    desk = handoff(triage, to=[billing], name="desk")
    rows = [{"input": f"Refund {n}.", "expected": "Refunded."} for n in ORDERS]
    report = desk.optimize(rows, metrics=["exact_match"], max_evals=20)
    assert report.kind == "handoff"
    assert report.best_config == {"triage.system_prompt": "Answer, and send refunds to billing."}
