"""M4: ``agent.optimize``, ``Agent(tuned=...)``, run metrics and deps in evaluations.

Every test runs offline on a :class:`ScriptedProvider`. The scripted model
looks an order up only when the system prompt tells it to (or when it is asked
as ``scripted-large``), so a search has one change worth finding.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from adapt_agent.core.messages import Message
from adapt_agent.exceptions import ConfigApplyError, ParameterWriteError
from adapt_agent.harness import Agent, Budget, RunContext, RunLog, ScriptedProvider, tool
from adapt_agent.harness.testing import reply, tool_calls
from adapt_agent.harness.tuning import TuningReport, run_metrics
from adapt_agent.optimization import LLMJudge, evaluate_agent
from adapt_agent.optimization.harvest import harvest
from adapt_agent.optimization.pricing import clear_model_prices, set_model_prices

REPO_ROOT = Path(__file__).resolve().parent.parent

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

PROMPT = "You are a concise support agent."
LOOK_IT_UP = "You are a concise support agent. Always look the order up before answering."
ONE_ORDER = "You are a concise support agent. Look up order 1040 only."


@tool
def lookup_order(order_id: str) -> dict:
    """The status of an order."""
    return {"order_id": order_id, "status": ORDERS[order_id]}


@tool
def refund(order_id: str, amount: float) -> str:
    """Refund an order."""
    return f"Refunded {amount} on {order_id}."


def turn(request: Any) -> Any:
    last = request.messages[-1]
    if last.tool_results:
        result = last.tool_results[0]
        if result.is_error:
            return reply("Sorry, I could not look that up.", usage=(100, 10))
        order = json.loads(result.content)
        return reply(f"Order {order['order_id']} is {order['status']}.", usage=(900, 150))
    order_id = re.search(r"\d{4}", last.text).group()
    system = request.system or ""
    looks = (
        "look the order up" in system
        or ("order 1040 only" in system and order_id == "1040")
        or request.settings.get("model") == "scripted-large"
    )
    if looks and "lookup_order" in request.tool_names:
        return tool_calls(("lookup_order", {"order_id": order_id}), usage=(800, 120))
    return reply(f"Order {order_id} is on its way.", usage=(700, 400))


def support(model: str = "scripted", **kw: Any) -> Agent:
    kw.setdefault("system_prompt", PROMPT)
    return Agent(
        name="support",
        model=ScriptedProvider(turn, model=model),
        tools=[lookup_order, refund],
        **kw,
    )


def make_rows(orders: list[str] | None = None) -> list[dict[str, Any]]:
    return [
        {
            "input": f"Where is order {order_id}?",
            "expected": f"Order {order_id} is {ORDERS[order_id]}.",
        }
        for order_id in (orders or list(ORDERS))
    ]


def trials_of(report: TuningReport, prompt: str) -> list[Any]:
    return [
        trial
        for trial in report.result.history
        if trial.config.get("support.system_prompt") == prompt
    ]


def lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


@pytest.fixture
def no_prices() -> Iterator[None]:
    clear_model_prices()
    yield
    clear_model_prices()


# -- importing stays light -------------------------------------------------------------------

#: The optimisation stack the harness may only import inside a function.
_HEAVY = {
    "adapt_agent.optimization.optimizers",
    "adapt_agent.optimization.target",
    "adapt_agent.optimization.evals",
    "adapt_agent.optimization.evaluation",
    "adapt_agent.optimization.performance",
    "adapt_agent.optimization.proposers",
    "adapt_agent.optimization.harvest",
}


def test_the_harness_imports_the_optimisers_only_when_tuning() -> None:
    """``import adapt_agent`` already loads the optimisers (the top-level package
    re-exports them), so this checks what the harness itself controls: none of
    its modules imports the optimisation stack at module level."""
    harness = REPO_ROOT / "adapt_agent" / "harness"
    assert (harness / "tuning.py").is_file()
    found: dict[str, list[str]] = {}
    for path in sorted(harness.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:  # module level only: a function may import what it needs
            names: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            heavy = sorted(set(names) & _HEAVY)
            if heavy:
                found.setdefault(path.name, []).extend(heavy)
    assert found == {}


# -- one call to tune ------------------------------------------------------------------------


def test_optimize_keeps_a_significant_change_and_writes_it(tmp_path: Path) -> None:
    agent = support(system_prompt_candidates=[LOOK_IT_UP])
    out = tmp_path / "tuned.yaml"
    report = agent.optimize(make_rows(), metrics=["exact_match"], out=out, max_evals=20)

    assert isinstance(report, TuningReport)
    assert report.improved and report.result.significant
    assert report.best_config == {"support.system_prompt": LOOK_IT_UP}
    assert report.config == {"support": {"system_prompt": LOOK_IT_UP}}
    assert report.path == str(out)
    written = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert written["support"] == {"system_prompt": LOOK_IT_UP}
    assert "baseline_fingerprint" in written["_provenance"]
    # The optimiser leaves the agent with what it kept.
    assert agent.system_prompt == LOOK_IT_UP
    assert "kept: support.system_prompt" in str(report)


def test_a_change_without_significance_is_not_kept(tmp_path: Path) -> None:
    """A candidate that helps one row of eight is not significant."""
    agent = support(system_prompt_candidates=[ONE_ORDER])
    out = tmp_path / "tuned.yaml"
    report = agent.optimize(make_rows(), metrics=["exact_match"], out=out, max_evals=20)

    assert not report.improved
    assert report.best_config == {} and report.config == {}
    tried = trials_of(report, ONE_ORDER)
    assert tried and not any(trial.accepted for trial in tried)
    # Better on the mean, but not shown to be.
    assert any(t.score > report.result.baseline_score and t.significant is False for t in tried)
    assert agent.system_prompt == PROMPT
    assert "support" not in yaml.safe_load(out.read_text(encoding="utf-8"))


def test_a_gain_too_few_rows_could_confirm_is_not_kept_by_default() -> None:
    """Four rows cannot make any gain significant. The library's optimisers keep
    such a change on its point estimate; ``agent.optimize`` does not, unless
    asked to."""
    rows = make_rows(["1040", "1041", "1042", "1043"])
    agent = support(system_prompt_candidates=[LOOK_IT_UP])
    report = agent.optimize(rows, metrics=["exact_match"], max_evals=20)
    assert report.best_config == {} and agent.system_prompt == PROMPT
    tried = trials_of(report, LOOK_IT_UP)
    assert tried and all(t.score == 1.0 and not t.accepted for t in tried)

    loose = support(system_prompt_candidates=[LOOK_IT_UP])
    kept = loose.optimize(rows, metrics=["exact_match"], max_evals=20, allow_small_sample=True)
    assert kept.best_config == {"support.system_prompt": LOOK_IT_UP}
    assert kept.result.significant is False  # kept, but not shown to be a gain


def test_optimize_takes_a_dataset_file_and_passes_options_through(tmp_path: Path) -> None:
    data = tmp_path / "golden.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in make_rows()), encoding="utf-8")
    seen: list[Any] = []
    agent = support(system_prompt_candidates=[LOOK_IT_UP])
    report = agent.optimize(str(data), metrics=["exact_match"], max_evals=20, on_trial=seen.append)
    assert report.improved and seen  # on_trial reached the optimiser
    with pytest.raises(TypeError, match="no_such_option"):
        support().optimize(make_rows(), metrics=["exact_match"], no_such_option=1)


# -- cost limits -----------------------------------------------------------------------------


def test_max_cost_needs_a_price_for_every_model_that_can_answer(no_prices: None) -> None:
    set_model_prices({"scripted": (1.0, 2.0)})
    agent = support(model_candidates=["scripted-large"])
    with pytest.raises(ValueError, match=r"no price is known for model\(s\) \['scripted-large'\]"):
        agent.optimize(make_rows(), metrics=["exact_match"], max_cost=1.0)
    with pytest.raises(ValueError, match="'cost' constraint"):
        agent.optimize(make_rows(), metrics=["exact_match"], constraints={"cost": ("<=", 1.0)})
    assert agent.provider.requests == []  # refused before any run
    # A fallback answers too, so its model needs a price as well.
    backed = support(fallbacks=[ScriptedProvider(turn, model="backup")])
    with pytest.raises(ValueError, match="'backup'"):
        backed.optimize(make_rows(), metrics=["exact_match"], max_cost=1.0)
    # A latency constraint needs no price.
    report = support().optimize(
        make_rows(), metrics=["exact_match"], max_evals=5, constraints={"latency": ("<=", 10.0)}
    )
    assert report.best_config == {}


def test_max_cost_caps_what_the_search_spends(no_prices: None) -> None:
    set_model_prices({"scripted": (1.0, 2.0)})
    agent = support(system_prompt_candidates=[LOOK_IT_UP])
    report = agent.optimize(make_rows(), metrics=["exact_match"], max_cost=0.05, max_evals=60)
    assert report.result.budget_exhausted.startswith("max_cost")
    assert report.result.usage["cost_usd"] < 0.06


def test_a_cost_constraint_is_relative_to_the_untuned_agent(no_prices: None) -> None:
    """``{"cost": ("<=", 1.0)}`` means "no dearer than now"."""
    set_model_prices({"scripted": (1.0, 2.0), "scripted-large": (30.0, 60.0)})
    free = support(model_candidates=["scripted-large"])
    report = free.optimize(make_rows(), metrics=["exact_match"], max_evals=20)
    assert report.best_config == {"support.model": "scripted-large"}  # better, and dearer

    held = support(model_candidates=["scripted-large"])
    report = held.optimize(
        make_rows(), metrics=["exact_match"], max_evals=20, constraints={"cost": ("<=", 1.0)}
    )
    assert report.best_config == {} and held.model_id == "scripted"
    broken = [v for trial in report.result.history for v in trial.constraint_violations]
    assert any(v.startswith("cost ") and "x baseline" in v for v in broken)


# -- the judge's tool suggestions ------------------------------------------------------------


def test_tool_suggestions_go_into_the_report_and_nothing_is_added() -> None:
    asked: list[str] = []

    def complete(prompt: str, system: str | None = None) -> str:
        if system and "agent architect" in system:
            asked.append(prompt)
            return json.dumps(
                {
                    "tools": [
                        {
                            "name": "track_parcel",
                            "description": "Where a parcel is now.",
                            "rationale": "Customers ask where their order is.",
                        }
                    ]
                }
            )
        return ""  # no rewrites, no critiques

    agent = support()
    report = agent.optimize(
        make_rows(), metrics=["exact_match"], judge=LLMJudge(complete), max_evals=20
    )
    assert asked, "the judge was never asked for tools"
    assert report.tool_suggestions
    assert all("track_parcel" in item for item in report.tool_suggestions)
    assert set(report.tool_suggestions) <= set(report.recommendations)
    assert "track_parcel" in str(report)
    # Advisory only: nothing was added, and nothing was kept.
    assert sorted(agent.toolbox) == ["lookup_order", "refund"]
    assert "track_parcel" not in json.dumps(report.config)
    # Beside explicit metrics, the judge scores nothing of its own.
    assert report.result.history
    assert all(set(trial.metrics) == {"exact_match"} for trial in report.result.history)


# -- run metrics from the run log ------------------------------------------------------------


def test_run_metrics_from_the_agents_own_log_appear_in_the_report(tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    agent = support(run_log=RunLog(log), system_prompt_candidates=[LOOK_IT_UP])
    for order_id in ORDERS:
        agent.run(f"Where is order {order_id}?")
    other = Agent(
        name="other", model=ScriptedProvider([reply("hi", usage=(1, 1))]), run_log=RunLog(log)
    )
    other.run("hello")
    report = agent.optimize(make_rows(), metrics=["exact_match"], max_evals=20)

    assert report.run_log == str(log)
    assert report.run_metrics["total_executions"] == len(ORDERS)  # not the other agent's run
    assert report.run_metrics["success_rate"] == 1.0
    (suggestion,) = report.performance_suggestions
    assert suggestion["metric"] == "token_usage" and suggestion["value"] == 1100
    assert "High token usage" in str(report)
    assert report.improved  # in the same report as the optimiser's result


def test_run_metrics_read_a_named_log_and_count_failures(tmp_path: Path) -> None:
    log = tmp_path / "elsewhere.jsonl"
    records = [
        {
            "agent": "support",
            "stop_reason": "end_turn",
            "duration_s": 7.0,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
        {
            "agent": "support",
            "stop_reason": "error",
            "duration_s": 9.0,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        },
        {"agent": "support", "stop_reason": "max_turns", "duration_s": 5.0, "usage": {}},
        {"agent": "someone", "stop_reason": "end_turn", "duration_s": 99.0},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    stats, suggestions = run_metrics(records, agent="support")
    assert stats == {"total_executions": 3, "avg_execution_time": 7.0, "success_rate": 1 / 3}
    assert [s["metric"] for s in suggestions] == ["execution_time"]

    report = support().optimize(make_rows(), metrics=["exact_match"], max_evals=5, run_log=log)
    assert report.run_log == str(log) and report.run_metrics == stats
    with pytest.raises(FileNotFoundError):
        support().optimize(make_rows(), metrics=["exact_match"], run_log=tmp_path / "missing.jsonl")
    with pytest.raises(TypeError, match="run_log must be"):
        support().optimize(make_rows(), metrics=["exact_match"], run_log=42)
    # No log at all: no run metrics, and no error.
    assert support().optimize(make_rows(), metrics=["exact_match"], max_evals=5).run_metrics == {}


def test_the_searchs_runs_are_kept_out_of_the_agents_log(tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    sink = RunLog(log)
    agent = support(run_log=sink, system_prompt_candidates=[LOOK_IT_UP])
    agent.run("Where is order 1040?")
    assert len(lines(log)) == 1
    agent.optimize(make_rows(), metrics=["exact_match"], max_evals=20)
    assert len(lines(log)) == 1  # none of the search's runs
    assert agent.run_log is sink
    agent.run("Where is order 1041?")
    assert len(lines(log)) == 2

    def stop(trial: Any) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        agent.optimize(make_rows(), metrics=["exact_match"], max_evals=20, on_trial=stop)
    assert agent.run_log is sink  # put back however the search ends


# -- deps ------------------------------------------------------------------------------------


class _Secret:
    """Dependencies whose text must never reach a record."""

    def __repr__(self) -> str:
        return "SECRET-DEPS-7f3a"

    __str__ = __repr__


def deps_tool(seen: list[bool], secret: _Secret) -> Any:
    @tool
    def lookup_order(ctx: RunContext[_Secret], order_id: str) -> dict:
        """The status of an order."""
        seen.append(ctx.deps is secret)
        return {"order_id": order_id, "status": ORDERS[order_id]}

    return lookup_order


def test_deps_reach_every_run_of_a_search_and_no_record(tmp_path: Path) -> None:
    secret, seen = _Secret(), []
    log = tmp_path / "runs.jsonl"

    built: list[Agent] = []

    def build() -> Agent:
        built.append(
            Agent(
                name="support",
                model=ScriptedProvider(turn),
                system_prompt=LOOK_IT_UP,  # every run calls the tool
                tools=[deps_tool(seen, secret)],
                run_log=RunLog(log),
            )
        )
        return built[-1]

    agent = build()
    out, checkpoint = tmp_path / "tuned.yaml", tmp_path / "trials.jsonl"
    report = agent.optimize(
        make_rows(),
        metrics=["exact_match"],
        deps=secret,
        out=out,
        checkpoint_path=checkpoint,
        max_evals=20,
        agent_factory=build,
        candidate_workers=2,
    )
    assert len(seen) > len(ORDERS) and all(seen)
    # The copies agent_factory built ran too, with the deps, and logged nothing.
    assert len(built) == 3 and all(copy.provider.requests for copy in built[1:])
    assert lines(log) == []
    for text in (
        out.read_text(encoding="utf-8"),
        checkpoint.read_text(encoding="utf-8"),
        json.dumps(report.to_dict(), default=repr),
        str(report),
    ):
        assert "SECRET-DEPS" not in text

    # evaluate_agent, the harness path: every run gets them; no record holds them.
    seen.clear()
    evaluated = evaluate_agent(agent, make_rows(), metrics=["exact_match"], deps=secret)
    assert evaluated.aggregate["exact_match"] == 1.0
    assert len(seen) == len(ORDERS) and all(seen)
    assert "SECRET-DEPS" not in json.dumps(evaluated.to_dict(), default=repr)
    assert "SECRET-DEPS" not in log.read_text(encoding="utf-8")
    with pytest.raises(TypeError, match="harness agent"):
        evaluate_agent(lambda text: text, make_rows(), metrics=["exact_match"], deps=secret)


# -- loaded at start -------------------------------------------------------------------------


def tuned_file(tmp_path: Path) -> Path:
    out = tmp_path / "tuned.yaml"
    report = support(system_prompt_candidates=[LOOK_IT_UP]).optimize(
        make_rows(), metrics=["exact_match"], out=out, max_evals=20
    )
    assert report.improved
    return out


def test_a_tuned_config_is_applied_when_the_agent_is_built(tmp_path: Path) -> None:
    out = tuned_file(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing drifted, so nothing to warn about
        agent = support(tuned=out)
    assert agent.system_prompt == LOOK_IT_UP
    assert agent.tuned_config is not None and agent.tuned_config.provenance["schema_version"] == 1
    # ...and it changes what runs.
    result = agent.run("Where is order 1043?")
    assert result.trajectory.tool_names == ["lookup_order"]
    assert result.output == "Order 1043 is lost."
    assert agent.provider.requests[0].system == LOOK_IT_UP
    assert support().tuned_config is None


def test_a_drifted_config_warns_and_is_still_applied(tmp_path: Path) -> None:
    out = tuned_file(tmp_path)
    with pytest.warns(UserWarning, match=r"different baseline: support\.model"):
        agent = support(model="scripted-2", tuned=out)
    assert agent.system_prompt == LOOK_IT_UP  # applied, and not silently


def test_applying_a_tuned_config_is_strict(tmp_path: Path) -> None:
    path = tmp_path / "hand.yaml"
    path.write_text("support:\n  temprature: 0.2\n", encoding="utf-8")
    with pytest.raises(ConfigApplyError, match="temprature"):
        support(tuned=path)
    path.write_text("support:\n  max_turns: 999\n", encoding="utf-8")
    with pytest.raises(ConfigApplyError, match="max_turns"):
        support(tuned=path)
    # A config tuned for another agent does not fit this one.
    path.write_text("billing:\n  system_prompt: Hello.\n", encoding="utf-8")
    with pytest.raises(ConfigApplyError, match="billing.system_prompt"):
        support(tuned=path)
    # Nothing is half-applied: a good key beside a bad one is not written either.
    path.write_text("support:\n  system_prompt: New.\n  max_turns: 999\n", encoding="utf-8")
    with pytest.raises(ConfigApplyError):
        support(tuned=path)
    path.write_text("support:\n  max_turns: 4\n", encoding="utf-8")
    assert support(tuned=path).max_turns == 4


@pytest.mark.parametrize(
    "line",
    [
        "system_prompt: 5",
        "few_shot: 7",
        "few_shot: null",
        "few_shot: [{role: user}]",  # a message with no content
        "tool.lookup_order.description: 3",
        "tool.lookup_order.description: ''",
        "max_turns: 2.5",
        "max_turns: true",
    ],
)
def test_a_tuned_value_of_the_wrong_type_is_refused(tmp_path: Path, line: str) -> None:
    """Refused as the config is applied, not at the agent's first run."""
    path = tmp_path / "hand.yaml"
    path.write_text(f"support:\n  {line}\n", encoding="utf-8")
    with pytest.raises((ConfigApplyError, ParameterWriteError)):
        support(tuned=path)


def test_tuned_few_shot_messages_are_read_as_the_constructor_reads_them(tmp_path: Path) -> None:
    path = tmp_path / "hand.yaml"
    path.write_text(
        "support:\n"
        "  few_shot:\n"
        "    - {role: user, content: 'Where is order 1?'}\n"
        "    - {role: assistant, content: 'Order 1 is lost.'}\n",
        encoding="utf-8",
    )
    agent = support(tuned=path)
    assert isinstance(agent.few_shot, list)
    assert all(isinstance(message, Message) for message in agent.few_shot)
    assert [message.role for message in agent.few_shot] == ["user", "assistant"]
    agent.run("Where is order 1043?")
    assert agent.provider.requests[0].messages[0].text == "Where is order 1?"


def test_a_tuned_model_needs_a_price_under_a_cost_budget(tmp_path: Path, no_prices: None) -> None:
    set_model_prices({"scripted": (1.0, 2.0)})
    path = tmp_path / "tuned.yaml"
    path.write_text("support:\n  model: unpriced-model\n", encoding="utf-8")
    assert support(tuned=path).model_id == "unpriced-model"  # no budget, no price needed
    with pytest.raises(ValueError, match="no price is known for model 'unpriced-model'"):
        support(tuned=path, budget=Budget(cost=1.0))


# -- the example's path, end to end ----------------------------------------------------------


def test_from_a_run_log_to_an_agent_that_loads_its_tuned_config(tmp_path: Path) -> None:
    """The M4 loop: run log -> harvested rows -> filled in -> tuned -> loaded."""
    log = tmp_path / "runs.jsonl"
    serving = support(run_log=RunLog(log), system_prompt_candidates=[LOOK_IT_UP])
    for order_id in ORDERS:
        serving.run(f"Where is order {order_id}?")
    rows = harvest(log)
    assert len(rows) == len(ORDERS) and all(row["expected"] is None for row in rows)
    for row in rows:  # what a person does: write the right answers in
        order_id = re.search(r"\d{4}", row["input"]).group()
        row["expected"] = f"Order {order_id} is {ORDERS[order_id]}."
    out = tmp_path / "tuned.yaml"
    report = serving.optimize(rows, metrics=["exact_match"], out=out, max_evals=20)
    assert report.improved and report.run_metrics["total_executions"] == len(ORDERS)

    restarted = support(tuned=out)
    assert restarted.run("Where is order 1047?").output == "Order 1047 is cancelled."


def test_the_tuning_example_runs_with_warnings_as_errors() -> None:
    script = REPO_ROOT / "examples" / "21_harness_tuning_loop.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
    for key in [k for k in env if k.endswith("_API_KEY")]:
        del env[key]
    done = subprocess.run(
        [sys.executable, "-W", "error", str(script)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    out = done.stdout
    assert "harvested 8 rows" in out
    assert "kept: support.system_prompt" in out
    assert "High token usage" in out
    assert "tuned system prompt loaded: True" in out
    assert "Order 1043 is lost." in out
