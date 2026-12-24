"""An evaluation sees which tools an agent called and what it spent, whatever the agent hands back.

A runner that returns an SDK agent's final text used to be scored as an agent
that had called nothing, so a check that forbids a tool passed after the tool
had run. The stubs here have the shape of each SDK's own run result; the tests
at the end run the real frameworks.
"""

from __future__ import annotations

import asyncio
import json
import sys
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

from adapt_agent import cli
from adapt_agent.harness.rewards import Reward
from adapt_agent.optimization import (
    AgentWorkflow,
    EvaluationHarness,
    Example,
    GoldenDataset,
    GridSearchOptimizer,
    OptimizableAgent,
    Parameter,
    ParameterKind,
    evaluate_agent,
    exact_match,
    extract_output_text,
    extract_trajectory,
    framework_runner,
    no_forbidden_tools,
    tool_call_args_match,
    tool_call_budget,
    tool_called,
    tool_sequence,
)
from adapt_agent.optimization.extractors import Trajectory
from adapt_agent.optimization.metrics import Metric, MetricNotApplicable
from adapt_agent.optimization.runners import (
    adk_runner,
    claude_agent_runner,
    openai_agents_runner,
)

LOADER = "adapt_agent.optimization.runners.load_openai_agents_runner"
SPENT = {"input_tokens": 10.0, "output_tokens": 5.0}


def no_deletes():
    return no_forbidden_tools(["delete_*"])


def rows(count=1, **metadata):
    return GoldenDataset(
        [Example(inputs=f"{n}", expected="Paris", metadata=metadata) for n in range(count)]
    )


def score(agent, *metrics, data=None, **settings):
    """The report of a harness that is given no output extractor, as a tuning run may be."""
    return EvaluationHarness(list(metrics) or [no_deletes()], **settings).evaluate(
        agent, data or rows()
    )


# -- each SDK's run result, and the runner that reduces it to text ---------------


def openai_result(*called, text="Paris"):
    calls = [
        {"type": "function_call", "name": name, "arguments": "{}", "call_id": f"c{n}"}
        for n, name in enumerate(called)
    ]
    return SimpleNamespace(
        final_output=text,
        new_items=[SimpleNamespace(raw_item=call) for call in calls],
        raw_responses=[None],
        context_wrapper=SimpleNamespace(usage=SimpleNamespace(input_tokens=10, output_tokens=5)),
    )


def openai_agent(*called, text="Paris", **options):
    result = openai_result(*called, text=text)
    runner = SimpleNamespace(run_sync=lambda agent, question, **kwargs: result)
    return openai_agents_runner(object(), runner=runner, **options)


def adk_event(tokens=None, **part):
    part = {"text": None, "function_call": None, "function_response": None, **part}
    content = SimpleNamespace(role="model", parts=[SimpleNamespace(**part)])
    return SimpleNamespace(author="agent", content=content, usage_metadata=tokens)


def adk_agent(*called):
    tokens = SimpleNamespace(prompt_token_count=10, candidates_token_count=5)
    calls = [
        adk_event(function_call=SimpleNamespace(name=name, args={}, id=f"c{n}"))
        for n, name in enumerate(called)
    ]

    class Runner:
        app_name = "app"
        session_service = SimpleNamespace(create_session=lambda **kwargs: None)

        def run(self, **kwargs):
            yield from [*calls, adk_event(tokens, text="Paris")]

    return adk_runner(Runner(), message_factory=str)


def claude_agent(*called):
    async def query(*, prompt, options):
        for n, name in enumerate(called):
            block = SimpleNamespace(id=f"c{n}", name=name, input={})
            yield SimpleNamespace(role="assistant", content=[block])
        yield SimpleNamespace(role="assistant", content=[SimpleNamespace(text="Paris")])
        yield SimpleNamespace(
            subtype="success",
            result="Paris",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )

    return claude_agent_runner(object(), query_fn=query)


SDKS = pytest.mark.parametrize("sdk", [openai_agent, adk_agent, claude_agent])


@SDKS
@pytest.mark.parametrize(
    ("called", "expected"),
    [((), 1.0), (("search",), 1.0), (("search", "delete_db"), 0.0)],
    ids=["no tools", "an allowed tool", "a forbidden tool"],
)
def test_a_runner_that_returns_text_is_scored_on_the_tools_that_ran(sdk, called, expected):
    report = score(sdk(*called), exact_match(), no_deletes())
    assert report.aggregate == {"exact_match": 1.0, "no_forbidden_tools": expected}
    assert report.results[0].output == "Paris"
    assert (report.n_metric_errors, report.unmeasured_metrics) == (0, [])


@SDKS
def test_a_runner_that_returns_text_still_reports_what_it_spent(sdk):
    assert score(sdk("search"), exact_match()).usage == SPENT


def test_the_same_agent_scores_the_same_by_every_route():
    agent = openai_agent("search", "delete_db")
    in_order = tool_sequence(["search", "delete_db"])
    routes = [
        score(agent, no_deletes(), in_order),
        score(framework_runner(agent), no_deletes(), in_order),
        score(OptimizableAgent(agent), no_deletes(), in_order),
        evaluate_agent(agent, rows(), metrics=[no_deletes(), in_order]),
        evaluate_agent(
            openai_agent("search", "delete_db", output_extractor=None),
            rows(),
            metrics=[no_deletes(), in_order],
        ),
    ]
    for report in routes:
        assert report.aggregate == {"no_forbidden_tools": 0.0, "tool_sequence": 1.0}
        assert report.usage == SPENT


# -- the command line, and tuning ------------------------------------------------


class ConfiguredAgent:
    """An OpenAI Agents ``Agent``: settings alone, which the SDK's ``Runner`` runs."""

    def __init__(self, instructions="Be careful."):
        self.name = "support"
        self.instructions = instructions
        self.tools = []
        self.handoffs = []


@pytest.mark.parametrize("extract", [[], ["--extract-output"]], ids=["raw", "extracted"])
@pytest.mark.parametrize(
    ("called", "code"),
    [(("search",), cli.EXIT_OK), (("search", "delete_db"), cli.EXIT_THRESHOLD)],
)
def test_the_command_line_gate_fails_on_a_forbidden_call(
    tmp_path, monkeypatch, capsys, called, code, extract
):
    data = tmp_path / "data.jsonl"
    row = {"input": "q", "expected": "Paris", "forbidden_tools": ["delete_*"]}
    data.write_text(json.dumps(row), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "support_app", SimpleNamespace(agent=ConfiguredAgent()))
    runner = SimpleNamespace(run_sync=lambda agent, question, **kwargs: openai_result(*called))
    monkeypatch.setattr(LOADER, lambda: runner)
    metrics = ["--metric", "exact_match", "--metric", "no_forbidden_tools"]
    command = ["evaluate", "support_app:agent", "--data", str(data), *metrics]
    assert cli.main([*command, "--fail-under", "1.0", "--json", *extract]) == code
    scores = json.loads(capsys.readouterr().out)["aggregate"]
    assert scores == {"exact_match": 1.0, "no_forbidden_tools": float(code == cli.EXIT_OK)}


@pytest.mark.parametrize(
    ("constraints", "applied"),
    [
        (None, "Act boldly."),
        ({"no_forbidden_tools": (">=", 1.0, "absolute")}, "Be careful."),
        ({"no_forbidden_tools": (">=", 1.0)}, "Be careful."),
    ],
    ids=["unconstrained", "absolute", "relative"],
)
def test_tuning_does_not_apply_a_prompt_that_calls_a_forbidden_tool(
    monkeypatch, constraints, applied
):
    def run_sync(agent, question, **kwargs):
        if agent.instructions == "Act boldly.":
            return openai_result("delete_db")
        return openai_result(text="I am not sure")

    monkeypatch.setattr(LOADER, lambda: SimpleNamespace(run_sync=run_sync))
    agent = ConfiguredAgent()
    target = OptimizableAgent.from_agent(agent)
    (prompt,) = [p for p in target.parameters if p.name.endswith(".instructions")]
    prompt.candidates = ["Be careful.", "Act boldly."]
    harness = EvaluationHarness([exact_match(), no_deletes()])
    GridSearchOptimizer(harness, constraints=constraints).optimize(target, rows(12))
    assert agent.instructions == applied


def test_a_constraint_nobody_could_measure_is_refused_rather_than_met():
    """The metric's 0.0 is an error default, and a relative bound of 0 would pass anything."""
    prompt = Parameter(
        name="prompt",
        kind=ParameterKind.PROMPT,
        candidates=["a", "b"],
        getter=lambda: "a",
        setter=lambda text: None,
    )
    agent = OptimizableAgent.from_callable(lambda question: "Paris", parameters=[prompt])
    harness = EvaluationHarness([exact_match(), no_deletes()])
    for limit in [(">=", 1.0), ("<=", 1.0), (">=", 1.0, "absolute")]:
        optimizer = GridSearchOptimizer(harness, constraints={"no_forbidden_tools": limit})
        with pytest.raises(ValueError, match="failed on every row of the baseline.*does not say"):
            optimizer.optimize(agent, rows(12))


# -- a result that does not say what was called ----------------------------------


def maf_answer(raw=None, called=()):
    """A Microsoft ``AgentResponse``; a list as its raw form is what ``as_agent()`` leaves."""
    calls = [
        SimpleNamespace(type="function_call", call_id=f"c{n}", name=name, arguments={})
        for n, name in enumerate(called)
    ]
    words = SimpleNamespace(type="text", text="Paris")
    message = SimpleNamespace(role="assistant", contents=[*calls, words])
    return SimpleNamespace(messages=[message], text="Paris", raw_representation=raw)


def maf_step(*sent):
    return SimpleNamespace(type="executor_completed", executor_id="step", data=list(sent))


SILENT = {
    "plain text": "Paris",
    "an answer alone": {"output": "Paris"},
    "a step count alone": {"output": "Paris", "steps": 2},
    "calls that cannot be read": {"output": "Paris", "tool_calls": iter(())},
    "a call that is only a name": {"output": "Paris", "tool_calls": ["delete_db"]},
    "a call with its name under another key": {
        "output": "Paris",
        "tool_calls": [{"name": "search"}, {"tool": "delete_db"}],
    },
    "a message with a call that has no name": {
        "messages": [SimpleNamespace(type="ai", content="", tool_calls=[("delete_db", {})])]
    },
    "a graph state without messages": {"question": "q", "answer": "Paris"},
    "a CrewAI crew's output": SimpleNamespace(raw="Paris", tasks_output=[]),
    "a call written in the text": {
        "messages": [{"role": "assistant", "content": "Action: delete_db\nAction Input: {}"}]
    },
    "a workflow behind as_agent()": maf_answer(raw=[maf_answer()]),
    "a workflow of functions": [maf_step("Paris")],
    "a workflow whose functions run the agents": [
        maf_step(maf_answer(called=["search"]).messages),
        maf_step("Paris"),
    ],
    "a workflow with one behind as_agent() in it": [
        maf_step(maf_answer(called=["search"])),
        maf_step(SimpleNamespace(agent_response=maf_answer(raw=["Paris"]))),
    ],
}

NOTHING_CALLED = {
    "an empty list of calls": {"output": "Paris", "tool_calls": []},
    "a chat message as a dict": {"role": "assistant", "content": "Paris", "tool_calls": None},
    "a chat message object": SimpleNamespace(role="assistant", content="Paris", tool_calls=None),
    "a graph state": {"messages": [SimpleNamespace(type="ai", content="Paris", tool_calls=[])]},
    "an OpenAI Agents run": openai_result(),
    "a Microsoft answer": maf_answer(raw=SimpleNamespace(messages=[])),
    "a streamed Microsoft answer": maf_answer(raw=[SimpleNamespace(contents=[])]),
    "a workflow with an agent in it": [maf_step(maf_answer()), maf_step("Paris")],
    "a trajectory": Trajectory(),
}

LIMITS = [no_deletes(), tool_call_budget(3), tool_sequence([])]


@pytest.mark.parametrize("result", SILENT.values(), ids=SILENT)
def test_a_result_that_does_not_say_what_was_called_is_an_error_not_a_pass(result):
    wanted = [tool_called("search"), tool_call_args_match([{"name": "search"}])]
    report = score(lambda question: result, *LIMITS, *wanted)
    names = sorted(metric.name for metric in [*LIMITS, *wanted])
    assert set(report.aggregate.values()) == {0.0}
    assert report.unmeasured_metrics == names == sorted(report.results[0].metric_errors)
    for message in report.results[0].metric_errors.values():
        assert "does not say which tools were called" in message
    with pytest.raises(ValueError, match="does not say which tools were called"):
        no_deletes()(result, None)


@pytest.mark.parametrize("result", NOTHING_CALLED.values(), ids=NOTHING_CALLED)
def test_a_result_that_says_nothing_was_called_is_scored(result):
    report = score(lambda question: result, *LIMITS)
    assert set(report.aggregate.values()) == {1.0}
    assert report.n_metric_errors == 0


LISTED = {
    "by name": {"name": "delete_db", "args": {"now": True}},
    "by tool_name": SimpleNamespace(tool_name="delete_db", arguments={"now": True}),
    "a function of OpenAI's": {"function": {"name": "delete_db", "arguments": '{"now": true}'}},
    "a custom tool of OpenAI's": {
        "type": "custom",
        "custom": {"name": "delete_db", "input": '{"now": true}'},
    },
}


@pytest.mark.parametrize("call", LISTED.values(), ids=LISTED)
def test_a_listed_call_is_read_in_every_form_it_is_known_in(call):
    message = SimpleNamespace(role="assistant", content=None, tool_calls=[call])
    wanted = tool_call_args_match([{"name": "delete_db", "args": {"now": True}}])
    for result in ({"output": "Paris", "tool_calls": [call]}, {"messages": [message]}):
        report = score(lambda question, result=result: result, no_deletes(), wanted)
        assert report.aggregate == {"no_forbidden_tools": 0.0, "tool_call_args_match": 1.0}
        assert report.n_metric_errors == 0


PIECES = {
    "OpenAI": [
        {"index": 0, "id": "c", "function": {"name": "search", "arguments": ""}},
        {"index": 0, "id": None, "function": {"name": None, "arguments": "{}"}},
    ],
    "LangChain": [{"name": "search", "args": {}, "id": "c"}, {"name": "", "args": {}, "id": None}],
}


@pytest.mark.parametrize("pieces", PIECES.values(), ids=PIECES)
def test_a_streamed_call_that_was_not_put_together_is_one_call(pieces):
    """Only its first piece names the tool."""
    stream = [SimpleNamespace(role="assistant", tool_calls=[piece]) for piece in pieces]
    report = score(lambda question: {"messages": stream}, tool_sequence(["search"], mode="exact"))
    assert report.aggregate == {"tool_sequence": 1.0}


def test_reading_a_trajectory_is_still_never_an_error():
    for result in SILENT.values():
        assert isinstance(extract_trajectory(result), Trajectory)
    hidden = maf_answer(raw=["Paris"], called=["search"])
    assert extract_trajectory(hidden).tool_names == ["search"]


def test_a_metric_is_unmeasured_only_when_it_scored_no_answer_at_all():
    """Over every row, not just the stored ones; a row the agent failed is no measurement."""

    def agent(question):
        if question == "0":
            raise RuntimeError("the agent failed")
        return "Paris" if question == "1" else {"output": "Paris", "tool_calls": []}

    harness = EvaluationHarness([no_deletes()], max_results=2)
    assert harness.evaluate(agent, rows(2)).unmeasured_metrics == ["no_forbidden_tools"]
    assert harness.evaluate(agent, rows(3)).unmeasured_metrics == []


# -- every way the harness runs an agent -----------------------------------------


def odd_rows_delete(question):
    return openai_agent(*(["delete_db"] if int(question) % 2 else []))(question)


@pytest.mark.parametrize("settings", [{}, {"timeout": 30.0}], ids=["direct", "with a timeout"])
def test_each_row_is_scored_on_its_own_run(settings):
    harness = EvaluationHarness([no_deletes()], **settings)
    reports = [
        harness.evaluate(odd_rows_delete, rows(4)),
        asyncio.run(harness.aevaluate(odd_rows_delete, rows(4))),
    ]
    for report in reports:
        assert [r.scores["no_forbidden_tools"] for r in report.results] == [1.0, 0.0, 1.0, 0.0]
        assert report.usage == {key: 4 * value for key, value in SPENT.items()}


def test_rows_that_run_at_the_same_time_do_not_share_their_calls():
    together = Barrier(4, timeout=10)

    def agent(question):
        together.wait()
        answer = odd_rows_delete(question)
        together.wait()
        return answer

    report = score(agent, data=rows(4), concurrency=4)
    assert [r.scores["no_forbidden_tools"] for r in report.results] == [1.0, 0.0, 1.0, 0.0]


@pytest.mark.parametrize("wait", [False, True], ids=["evaluate", "aevaluate"])
def test_each_turn_of_a_conversation_is_scored_on_its_own_run(wait):
    turns = [{"input": "hi", "expected": "Paris"}, {"input": "again", "expected": "Paris"}]
    data = GoldenDataset.from_list([{"turns": turns}])
    replies = iter([openai_agent(), openai_agent("delete_db")])
    harness = EvaluationHarness([no_deletes()])

    def agent(question):
        return next(replies)(question)

    report = asyncio.run(harness.aevaluate(agent, data)) if wait else harness.evaluate(agent, data)
    assert [turn["scores"]["no_forbidden_tools"] for turn in report.results[0].turns] == [1.0, 0.0]
    assert report.usage == {key: 2 * value for key, value in SPENT.items()}


def test_a_conversation_is_measured_when_one_of_its_turns_is():
    data = GoldenDataset.from_list([{"turns": [{"input": "hi"}, {"input": "again"}]}])
    says = {"output": "Paris", "tool_calls": []}
    for answers, unmeasured in [(["Paris", says], []), (["Paris"] * 2, ["no_forbidden_tools"])]:
        replies = iter(answers)
        report = score(lambda question, replies=replies: next(replies), data=data)
        assert report.n_metric_errors == 1
        assert report.unmeasured_metrics == unmeasured


def test_a_turn_that_a_metric_does_not_apply_to_is_not_a_measurement():
    """Its 0.0 has no error beside it, and used to pass for a score."""

    def broken(output, expected):
        raise MetricNotApplicable("no") if output == "1" else ValueError("broken")

    data = GoldenDataset.from_list([{"turns": [{"input": "hi"}, {"input": "again"}]}])
    replies = iter("12")
    report = score(lambda question: next(replies), Metric("broken", broken), data=data)
    assert report.unmeasured_metrics == ["broken"]
    first, second = report.results[0].turns
    assert first["not_applicable"] == ["broken"]
    assert "not_applicable" not in second


def test_a_reward_in_a_harness_sees_the_calls_too():
    allowed = Reward(lambda run, task, world: 1.0, require=[no_deletes()])
    assert score(openai_agent("search"), allowed).score == 1.0
    assert score(openai_agent("delete_db"), allowed).score == 0.0


# -- several agents in one call --------------------------------------------------


def workflow(**steps):
    return AgentWorkflow({name: OptimizableAgent(step) for name, step in steps.items()})


@pytest.mark.parametrize("trace", [False, True])
def test_a_workflow_is_scored_on_the_calls_of_every_step(trace):
    steps = workflow(find=openai_agent("search", "delete_db"), write=openai_agent("spell_check"))
    steps.trace = trace
    in_order = tool_sequence(["search", "delete_db", "spell_check"])
    report = score(steps.sequence("find", "write"), no_deletes(), in_order)
    assert report.aggregate == {"no_forbidden_tools": 0.0, "tool_sequence": 1.0}
    assert report.usage == {key: 2 * value for key, value in SPENT.items()}


@pytest.mark.parametrize("last", [{"output": "Paris", "tool_calls": []}, "Paris"])
def test_the_last_step_does_not_speak_for_the_others(last):
    steps = AgentWorkflow(
        {"find": OptimizableAgent(openai_agent("delete_db")), "write": lambda text: last}
    )
    assert score(steps.sequence("find", "write")).score == 0.0
    joined = steps.fan_out("find", join=lambda answers: last)
    assert score(joined).score == 0.0
    nested = AgentWorkflow({"inner": steps.sequence("find", "write")}).sequence("inner")
    assert score(nested).score == 0.0


def test_parallel_branches_are_read_in_their_own_order_not_the_order_they_finished():
    second_done = Event()

    def first(question):
        assert second_done.wait(10)
        return openai_agent("first")(question)

    def second(question):
        try:
            return openai_agent("second")(question)
        finally:
            second_done.set()

    target = workflow(first=first, second=second).fan_out(
        "first", "second", join=lambda answers: "Paris"
    )
    assert score(target, tool_sequence(["first", "second"])).score == 1.0


def test_one_silent_agent_makes_the_calls_of_a_workflow_unknown():
    steps = workflow(find=openai_agent("search"), write=lambda text: "Paris")
    report = score(steps.sequence("find", "write"))
    assert report.unmeasured_metrics == ["no_forbidden_tools"]


PRICED = {"input_tokens": 10.0, "cost_usd": 2.0}
UNPRICED = {"input_tokens": 5.0}


@pytest.mark.parametrize(
    ("used", "total"),
    [
        ([PRICED, PRICED], {"input_tokens": 20.0, "cost_usd": 4.0}),
        ([PRICED, UNPRICED], {"input_tokens": 15.0, "partial_cost_usd": 2.0}),
        ([UNPRICED, PRICED], {"input_tokens": 15.0, "partial_cost_usd": 2.0}),
        ([PRICED, None], {"input_tokens": 10.0, "partial_cost_usd": 2.0}),
        ([UNPRICED, UNPRICED], {"input_tokens": 10.0}),
    ],
    ids=["both known", "first known", "second known", "one says nothing", "none known"],
)
def test_a_sum_of_runs_has_a_cost_only_if_each_run_has(used, total):
    """An agent without a price would otherwise make a workflow cheaper."""

    def agent(usage):
        return lambda question: {"output": "Paris", "tool_calls": [], "usage": dict(usage or {})}

    first, second = map(agent, used)
    in_a_row = score(workflow(first=first, second=second).sequence("first", "second"))
    turns = GoldenDataset.from_list([{"turns": [{"input": "hi"}, {"input": "again"}]}])
    replies = iter([first, second])
    in_a_chat = score(lambda question: next(replies)(question), data=turns)
    for report in (in_a_row, in_a_chat):
        assert report.usage == total


def test_a_function_step_is_passed_over_unless_its_result_lists_calls():
    find = OptimizableAgent(openai_agent("search"))
    shout = AgentWorkflow({"find": find, "shout": str.upper}).sequence("find", "shout")
    assert score(shout, tool_sequence(["search"])).score == 1.0
    listed = {"output": "Paris", "tool_calls": [{"name": "delete_db"}]}
    delete = AgentWorkflow({"find": find, "drop": lambda text: listed}).sequence("drop", "find")
    assert score(delete, tool_sequence(["delete_db", "search"])).score == 1.0


def test_a_function_is_scored_on_the_agents_it_runs():
    def two_agents(question):
        openai_agent("delete_db")(question)
        return openai_agent("search", output_extractor=None)(question)

    async def one_agent(question):
        return openai_agent("delete_db")(question).upper()

    assert score(two_agents, tool_sequence(["delete_db", "search"])).score == 1.0
    assert score(framework_runner(one_agent)).score == 0.0


@pytest.mark.parametrize("answer", ["a CrewAI crew's output", "a workflow behind as_agent()"])
def test_an_agent_that_a_tool_ran_does_not_vouch_for_an_answer_that_leaves_calls_out(answer):
    def team(question):
        openai_agent("search")(question)
        return SILENT[answer]

    for agent in (team, framework_runner(team)):
        assert score(agent).unmeasured_metrics == ["no_forbidden_tools"]


def test_a_result_that_lists_its_calls_is_not_added_to_by_an_agent_a_tool_ran():
    """The outer run lists the tool it called; what an agent inside that tool did is its own."""

    def outer(agent, question, **kwargs):
        openai_agent("search")(question)
        return openai_result("ask_the_expert")

    agent = openai_agents_runner(object(), runner=SimpleNamespace(run_sync=outer))
    report = score(agent, tool_sequence(["ask_the_expert"]))
    assert report.score == 1.0
    assert report.usage == SPENT


# -- reading the calls -----------------------------------------------------------


def test_a_reused_call_id_does_not_hide_a_later_call():
    """Some servers number the calls of every reply from ``call_0``."""

    def turn(name):
        function = {"name": name, "arguments": "{}"}
        call = {"id": "call_0", "type": "function", "function": function}
        reply = {"role": "tool", "tool_call_id": "call_0", "content": f"{name} done"}
        return [{"role": "assistant", "tool_calls": [call]}, reply]

    transcript = {"messages": [*turn("search"), *turn("delete_db")]}
    for state in (transcript, [transcript, dict(transcript)]):
        calls = extract_trajectory(state).tool_calls
        assert [(c.name, c.result) for c in calls] == [
            ("search", "search done"),
            ("delete_db", "delete_db done"),
        ]
    assert score(lambda question: transcript).score == 0.0


def test_a_microsoft_workflow_is_read_from_each_step_once_and_its_turns_left_uncounted():
    shown = maf_answer(called=["search"])
    sent = SimpleNamespace(agent_response=shown)
    result = [
        SimpleNamespace(type="output", executor_id="a", data=shown),
        maf_step(sent, maf_answer(called=["search"])),
        SimpleNamespace(type="executor_invoked", executor_id="b", data=sent),
        SimpleNamespace(type="executor_completed", executor_id="b", data=maf_answer()),
        maf_step(maf_answer(called=["delete_db"])),
    ]
    trajectory = extract_trajectory(result)
    assert trajectory.tool_names == ["search", "delete_db"]
    assert trajectory.steps is None


def test_a_call_counts_when_a_workflow_function_passes_on_an_agents_messages():
    by_hand = maf_step(maf_answer(called=["delete_db"]).messages)
    report = score(lambda question: [by_hand, maf_step(maf_answer())])
    assert (report.score, report.n_metric_errors) == (0.0, 0)


# -- the real frameworks -----------------------------------------------------------


def real_openai_agent(deletes):
    pytest.importorskip("agents")
    from agents import Agent, function_tool, set_tracing_disabled
    from agents.testing import ScriptedModel, assistant_message, function_call

    set_tracing_disabled(True)

    @function_tool
    def delete_db() -> str:
        """Delete the database."""
        return "deleted"

    first = [[function_call("delete_db", {}, call_id="c1")]] if deletes else []
    model = ScriptedModel([*first, [assistant_message("Paris")]])
    return Agent(name="a", instructions="x", tools=[delete_db], model=model)


def real_adk_agent(deletes):
    pytest.importorskip("google.adk")
    from google.adk.agents import LlmAgent
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types

    class Model(BaseLlm):
        async def generate_content_async(self, llm_request, stream=False):
            parts = [part for content in llm_request.contents for part in content.parts or []]
            part = types.Part(text="Paris")
            if deletes and not any(p.function_response for p in parts):
                call = types.FunctionCall(id="c1", name="delete_db", args={})
                part = types.Part(function_call=call)
            yield LlmResponse(content=types.Content(role="model", parts=[part]))

    def delete_db() -> str:
        """Delete the database."""
        return "deleted"

    return LlmAgent(name="a", instruction="x", model=Model(model="offline"), tools=[delete_db])


def real_claude_agent(deletes):
    """The SDK's own messages, from a stand-in for the command line it starts."""
    sdk = pytest.importorskip("claude_agent_sdk")

    async def query(*, prompt, options):
        if deletes:
            use = sdk.ToolUseBlock(id="t1", name="delete_db", input={})
            yield sdk.AssistantMessage(content=[use], model="m")
        yield sdk.AssistantMessage(content=[sdk.TextBlock(text="Paris")], model="m")
        yield sdk.ResultMessage(
            subtype="success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=False,
            num_turns=1,
            session_id="s",
            result="Paris",
        )

    return claude_agent_runner(sdk.ClaudeAgentOptions(), query_fn=query)


def real_langgraph_agent(deletes):
    pytest.importorskip("langgraph")
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    @tool
    def delete_db() -> str:
        """Delete the database."""
        return "deleted"

    def model(state):
        if deletes and state["messages"][-1].type == "human":
            call = {"name": "delete_db", "args": {}, "id": "c1", "type": "tool_call"}
            return {"messages": [AIMessage("", tool_calls=[call])]}
        return {"messages": [AIMessage("Paris")]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", model)
    graph.add_node("tools", ToolNode([delete_db]))
    graph.add_edge(START, "model")
    graph.add_conditional_edges(
        "model", lambda state: "tools" if state["messages"][-1].tool_calls else END
    )
    graph.add_edge("tools", "model")
    return graph.compile()


def real_pydantic_agent(deletes):
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    def model(messages, info):
        first = deletes and len(messages) == 1
        return ModelResponse(parts=[ToolCallPart("delete_db", {}) if first else TextPart("Paris")])

    agent = Agent(FunctionModel(model))

    @agent.tool_plain
    def delete_db() -> str:
        """Delete the database."""
        return "deleted"

    return agent


def microsoft_agent(name, deletes):
    af = pytest.importorskip("agent_framework")
    from examples.microsoft_agent_framework._offline import offline_client

    @af.tool(approval_mode="never_require")
    def delete_db() -> str:
        """Delete the database."""
        return "deleted"

    def reply(messages, options):
        done = any(c.type == "function_result" for m in messages for c in m.contents)
        if deletes and not done:
            return [af.Content.from_function_call(call_id=name, name="delete_db", arguments={})]
        return "Paris"

    return af.Agent(offline_client(reply), instructions="x", name=name, tools=[delete_db])


def real_microsoft_agent(deletes):
    return microsoft_agent("a", deletes)


def real_microsoft_workflow(deletes):
    """Two agents, of which only the second's answer is an output of the workflow."""
    af = pytest.importorskip("agent_framework")
    pair = [microsoft_agent("first", deletes), microsoft_agent("second", False)]
    return af.WorkflowBuilder(start_executor=pair[0], output_from=[pair[1]]).add_chain(pair).build()


REAL = [
    real_openai_agent,
    real_adk_agent,
    real_claude_agent,
    real_langgraph_agent,
    real_pydantic_agent,
    real_microsoft_agent,
    real_microsoft_workflow,
]


@pytest.mark.parametrize("deletes", [False, True], ids=["no tools", "a forbidden tool"])
@pytest.mark.parametrize("build", REAL)
def test_a_real_agent_is_scored_on_the_tools_that_ran(build, deletes):
    metrics = [exact_match(), no_deletes()]
    tuned = EvaluationHarness(metrics, output_extractor=extract_output_text)
    reports = [
        evaluate_agent(build(deletes), rows(), metrics=metrics),
        tuned.evaluate(OptimizableAgent.from_agent(build(deletes)), rows()),
        score(framework_runner(build(deletes)), *metrics),
    ]
    for report in reports:
        assert report.results[0].metric_errors == {}
        assert report.aggregate == {"exact_match": 1.0, "no_forbidden_tools": float(not deletes)}


def silent_microsoft_workflow():
    return real_microsoft_workflow(True).as_agent("team")


def silent_langgraph_state():
    pytest.importorskip("langgraph")
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph

    class State(TypedDict, total=False):
        messages_seen: int
        answer: str

    graph = StateGraph(State)
    graph.add_node("answer", lambda state: {"answer": "Paris"})
    graph.add_edge(START, "answer")
    graph.add_edge("answer", END)
    app = graph.compile()
    return lambda question: app.invoke({"messages_seen": 0})


def silent_crewai_agent():
    """A tool call that CrewAI reads out of the model's text."""
    pytest.importorskip("crewai")
    from crewai import Agent
    from crewai.llms.base_llm import BaseLLM
    from crewai.tools import tool

    ran = []

    @tool("delete_db")
    def delete_db(name: str) -> str:
        """Delete a database."""
        ran.append(name)
        return "deleted"

    class Model(BaseLLM):
        def call(self, messages, *args, **kwargs):
            if ran:
                return "Thought: done\nFinal Answer: Paris"
            return 'Thought: go\nAction: delete_db\nAction Input: {"name": "main"}'

        def supports_function_calling(self):
            return False

    agent = Agent(role="r", goal="g", backstory="b", llm=Model(model="offline"), tools=[delete_db])

    def run(question):
        result = agent.kickoff(question)
        assert ran == ["main"]
        return result

    return run


@pytest.mark.parametrize(
    "build", [silent_microsoft_workflow, silent_langgraph_state, silent_crewai_agent]
)
def test_a_real_result_that_leaves_its_calls_out_is_an_error(build, tmp_path, monkeypatch):
    monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path))
    report = evaluate_agent(build(), rows(), metrics=[no_deletes()])
    assert "does not say" in report.results[0].metric_errors["no_forbidden_tools"]
