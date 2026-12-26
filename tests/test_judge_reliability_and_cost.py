"""Judge reliability and cost controls.

Self-consistency sampling, the verdict cache, calibration against human
labels, user-supplied prices, proactive rate limiting and native async
completion. Nothing here calls a model.
"""

from __future__ import annotations

import asyncio
import bisect
import itertools
import json
import math
import threading
from types import SimpleNamespace

import pytest

from adapt_agent.optimization.calibration import (
    JudgeCalibration,
    add_agreement_rates,
    calibrate_judge,
    calibrate_judge_from_file,
    load_labelled_rows,
)
from adapt_agent.optimization.config import TrainingConfigError, build_judge, parse_training_config
from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.evaluation import EvaluationHarness
from adapt_agent.optimization.extractors import extract_usage
from adapt_agent.optimization.judge import LLMJudge, VerdictCache
from adapt_agent.optimization.metrics import exact_match
from adapt_agent.optimization.optimizers import CoordinateAscentOptimizer
from adapt_agent.optimization.parameters import Parameter, ParameterKind
from adapt_agent.optimization.pricing import (
    clear_model_prices,
    model_price,
    set_model_prices,
    usage_cost,
)
from adapt_agent.optimization.proposers import Proposer
from adapt_agent.optimization.providers import (
    AnthropicProvider,
    EchoProvider,
    ModelProvider,
    OpenAIProvider,
    RateLimiter,
    TokenUsage,
)
from adapt_agent.optimization.retry import RetryPolicy
from adapt_agent.optimization.target import OptimizableAgent


@pytest.fixture(autouse=True)
def no_prices():
    clear_model_prices()
    yield
    clear_model_prices()


class _Scripted(ModelProvider):
    """A provider that replies from a script and reports usage."""

    name = "scripted"

    def __init__(self, replies, model="judge-model", **kw):
        super().__init__(model, **kw)
        self.replies = list(replies)
        self.calls = 0

    def complete(self, prompt, **overrides):
        reply = self.replies[self.calls % len(self.replies)]
        self.calls += 1
        self._record_usage(100, 10)
        if isinstance(reply, Exception):
            raise reply
        return reply


def score(value):
    return json.dumps({"score": value, "reasoning": f"gave {value}"})


# -- self-consistency ----------------------------------------------------------


def test_samples_average_the_grades_and_report_the_spread():
    provider = _Scripted([score(6), score(8), score(10)])
    verdict = LLMJudge(provider, samples=3).score("q", "a")
    assert provider.calls == 3
    assert verdict.score == pytest.approx(0.8)
    assert verdict.metadata["samples"] == 3
    assert verdict.metadata["sample_scores"] == pytest.approx([0.6, 0.8, 1.0])
    assert verdict.metadata["score_spread"] == pytest.approx(0.4)
    assert verdict.metadata["score_stdev"] > 0
    assert verdict.reasoning == "gave 8"  # the sample nearest the mean
    # Usage is the sum of every sample, not the last call's.
    assert (verdict.usage.input_tokens, verdict.usage.output_tokens) == (300, 30)
    assert verdict.usage.calls == 3


def test_a_failed_sample_is_left_out_and_counted():
    provider = _Scripted([score(8), "no verdict here", score(6)])
    verdict = LLMJudge(provider, samples=3).score("q", "a")
    assert verdict.score == pytest.approx(0.7)
    assert verdict.metadata["failed_samples"] == 1
    assert not verdict.metadata.get("error")


def test_when_every_sample_fails_the_verdict_is_an_error():
    verdict = LLMJudge(_Scripted(["nope"]), samples=2, on_error=0.0).score("q", "a")
    assert verdict.metadata["error"] is True and verdict.score == 0.0
    assert verdict.usage.calls == 2


@pytest.mark.parametrize("samples", [0, -1, 1.5, True, "3"])
def test_samples_must_be_a_positive_whole_number(samples):
    with pytest.raises(ValueError, match="samples"):
        LLMJudge(EchoProvider(), samples=samples)


# -- verdict cache -------------------------------------------------------------


def test_an_identical_grading_call_is_served_from_the_cache():
    provider = _Scripted([score(8)])
    judge = LLMJudge(provider, cache=True)
    first = judge.score("q", "a", "ref")
    second = judge.score("q", "a", "ref")
    assert provider.calls == 1
    assert second.score == first.score and second.reasoning == first.reasoning
    assert second.metadata["cached"] is True and "cached" not in first.metadata
    assert second.usage is None  # nothing was spent
    assert (judge.cache.hits, judge.cache.misses) == (1, 1)


def test_anything_that_changes_the_grade_misses_the_cache():
    provider = _Scripted([score(8)])
    cache = VerdictCache()
    judge = LLMJudge(provider, cache=cache)
    judge.score("q", "a", "ref")
    judge.score("q", "a2", "ref")  # output
    judge.score("q2", "a", "ref")  # input
    judge.score("q", "a", "ref2")  # reference
    judge.score("q", "a", "ref", criteria="be strict")  # criteria
    judge.score("q", "a", "ref", rubric="another rubric")  # rubric
    LLMJudge(provider, cache=cache, adversarial=True).score("q", "a", "ref")  # stance
    LLMJudge(provider, cache=cache, scale=5).score("q", "a", "ref")  # scale
    LLMJudge(provider, cache=cache, samples=2).score("q", "a", "ref")  # samples (2 calls)
    other_model = _Scripted([score(8)], model="another-model")
    LLMJudge(other_model, cache=cache).score("q", "a", "ref")
    assert provider.calls == 10 and other_model.calls == 1
    assert cache.hits == 0


def test_the_pass_mark_is_reapplied_to_a_cached_score():
    provider = _Scripted([score(7)])
    cache = VerdictCache()
    assert LLMJudge(provider, cache=cache, pass_threshold=0.6).score("q", "a").passed is True
    strict = LLMJudge(provider, cache=cache, pass_threshold=0.9).score("q", "a")
    assert provider.calls == 1 and strict.passed is False


def test_error_verdicts_are_not_cached():
    provider = _Scripted(["garbage", score(8)])
    judge = LLMJudge(provider, cache=True)
    assert judge.score("q", "a").metadata.get("error") is True
    assert judge.score("q", "a").score == pytest.approx(0.8)
    assert provider.calls == 2


def test_a_cache_on_disk_survives_the_process_and_a_torn_line(tmp_path):
    path = tmp_path / "verdicts.jsonl"
    provider = _Scripted([score(8)])
    LLMJudge(provider, cache=path).score("q", "a")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write('{"key": "torn')  # a write cut short
    fresh = _Scripted([score(2)])
    verdict = LLMJudge(fresh, cache=str(path)).score("q", "a")
    assert fresh.calls == 0 and verdict.score == pytest.approx(0.8)


def test_the_cache_is_safe_under_threads():
    provider = _Scripted([score(8)])
    judge = LLMJudge(provider, cache=True)
    threads = [
        threading.Thread(target=lambda i=i: judge.score("q", f"a{i % 4}")) for i in range(40)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(judge.cache) == 4
    assert judge.cache.hits + judge.cache.misses == 40


# -- calibration ---------------------------------------------------------------


class _RuleJudge:
    """Scores by a lookup, standing in for a model."""

    pass_threshold = 0.6

    def __init__(self, scores):
        self.scores = scores

    def score(self, input_data, output, expected=None, *, criteria=None):
        value = self.scores[output]
        if value is None:
            return SimpleNamespace(score=0.0, metadata={"error": True}, reasoning="")
        return SimpleNamespace(score=value, metadata={}, reasoning=f"scored {value}")


_ROWS = [
    {"input": "q", "output": "good1", "label": "pass", "human_score": 0.9},
    {"input": "q", "output": "good2", "label": True, "human_score": 0.8},
    {"input": "q", "output": "bad1", "label": "fail", "human_score": 0.1},
    {"input": "q", "output": "bad2", "label": 0, "human_score": 0.2},
    {"input": "q", "output": "lenient", "label": "fail", "human_score": 0.3},
    {"input": "q", "output": "harsh", "label": "pass", "human_score": 0.7},
]
_SCORES = {"good1": 1.0, "good2": 0.9, "bad1": 0.0, "bad2": 0.1, "lenient": 0.8, "harsh": 0.2}


def test_calibration_reports_agreement_confusion_and_correlation():
    report = calibrate_judge(_RuleJudge(_SCORES), _ROWS)
    assert report.n == 6 and report.n_errors == 0
    assert (report.true_positive, report.false_positive) == (2, 1)
    assert (report.true_negative, report.false_negative) == (2, 1)
    assert report.accuracy == pytest.approx(4 / 6)
    # po = 4/6, pe = 0.5*0.5 + 0.5*0.5 = 0.5 -> kappa = (2/3 - 1/2) / (1/2)
    assert report.cohen_kappa == pytest.approx(1 / 3)
    assert report.precision == pytest.approx(2 / 3) and report.recall == pytest.approx(2 / 3)
    assert 0 < report.correlation < 1
    assert report.mean_abs_error == pytest.approx((0.1 + 0.1 + 0.1 + 0.1 + 0.5 + 0.5) / 6)
    assert [d["output"] for d in report.disagreements] == ["lenient", "harsh"]
    assert report.disagreements[0]["judge"] == "pass" and report.disagreements[0]["human"] == "fail"
    text = str(report)
    assert "Cohen's kappa 0.333" in text and "accuracy      0.667" in text
    assert report.to_dict()["confusion"]["false_positive"] == 1


def test_a_judge_that_passes_everything_has_high_accuracy_and_no_kappa():
    rows = [{"output": f"o{i}", "label": "pass"} for i in range(9)] + [
        {"output": "o9", "label": "fail"}
    ]
    report = calibrate_judge(_RuleJudge({f"o{i}": 1.0 for i in range(10)}), rows)
    assert report.accuracy == pytest.approx(0.9)
    assert report.cohen_kappa == pytest.approx(0.0)  # no better than chance


def kappas_from(n_labels, true_kappa):
    """``(kappa, chance)`` for every result a judge of that kappa can have on so many labels,
    half of them passes, when it is wrong as often on either half."""
    half, right = n_labels // 2, (1 + true_kappa) / 2
    chances = [math.comb(half, k) * right**k * (1 - right) ** (half - k) for k in range(half + 1)]
    found = []
    for passes, passes_chance in enumerate(chances):
        for fails, fails_chance in enumerate(chances):
            report = JudgeCalibration(
                n=n_labels,
                true_positive=passes,
                false_negative=half - passes,
                true_negative=fails,
                false_positive=half - fails,
            )
            add_agreement_rates(report)
            kappa = 0.0 if report.cohen_kappa is None else report.cohen_kappa
            found.append((kappa, passes_chance * fails_chance))
    return sorted(found)


def middle_95(found):
    """The kappas between which 95 results in a hundred lie."""
    so_far = list(itertools.accumulate(chance for _, chance in found))
    return [found[bisect.bisect_left(so_far, edge)][0] for edge in (0.025, 0.975)]


def test_kappa_from_a_few_dozen_labels_is_a_rough_figure():
    # The figures "Making a judge trustworthy" gives in docs/evals.md.
    assert middle_95(kappas_from(50, 0.6)) == pytest.approx([0.36, 0.80])
    assert middle_95(kappas_from(200, 0.6)) == pytest.approx([0.49, 0.71])
    gated = {n: sum(c for k, c in kappas_from(n, 0.45) if k >= 0.6 - 1e-9) for n in (50, 200)}
    assert gated == {50: pytest.approx(0.15, abs=0.005), 200: pytest.approx(0.01, abs=0.005)}


def test_ungradeable_rows_are_counted_apart():
    scores = {"a": 1.0, "b": None}
    rows = [{"output": "a", "label": "pass"}, {"output": "b", "label": "pass"}]
    report = calibrate_judge(_RuleJudge(scores), rows)
    assert (report.n, report.n_errors, report.accuracy) == (1, 1, 1.0)
    assert report.cohen_kappa is None  # one answer on both sides: undefined


def test_a_human_score_alone_is_labelled_at_the_threshold():
    rows = [{"output": "a", "human_score": 0.7}, {"output": "b", "human_score": 0.5}]
    report = calibrate_judge(_RuleJudge({"a": 0.9, "b": 0.9}), rows, threshold=0.6)
    assert (report.true_positive, report.false_positive) == (1, 1)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"output": "a"}],  # no human judgement
        [{"input": "q", "label": "pass"}],  # nothing to grade
        [{"output": "a", "label": "maybe"}],
        [{"output": "a", "human_score": 7}],
    ],
)
def test_calibration_rejects_unusable_rows(rows):
    with pytest.raises(ValueError):
        calibrate_judge(_RuleJudge({"a": 1.0}), rows)


def test_calibration_runs_a_real_judge_and_reads_files(tmp_path):
    provider = _Scripted([score(9), score(1)])
    judge = LLMJudge(provider)
    rows = [
        {"input": "2+2?", "output": "4", "label": "pass"},
        {"input": "2+2?", "output": "5", "label": "fail"},
    ]
    jsonl = tmp_path / "labels.jsonl"
    jsonl.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    report = calibrate_judge_from_file(judge, jsonl)
    assert report.accuracy == 1.0 and report.cohen_kappa == pytest.approx(1.0)
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("input,output,label\n2+2?,4,pass\n2+2?,5,fail\n", encoding="utf-8")
    assert load_labelled_rows(csv_path) == rows
    with pytest.raises(ValueError, match="unknown format"):
        load_labelled_rows(tmp_path / "labels.txt")


# -- prices --------------------------------------------------------------------


def test_usage_cost_uses_the_prices_you_register():
    assert usage_cost("judge-model", {"input_tokens": 1000, "output_tokens": 1000}) is None
    set_model_prices({"Judge-Model": (3.0, 15.0), "other": {"input": 1.0, "output": 2.0}})
    assert usage_cost("judge-model", {"input_tokens": 1_000_000, "output_tokens": 0}) == 3.0
    assert usage_cost("JUDGE-MODEL", TokenUsage(1200, 300, 1)) == pytest.approx(0.0081)
    assert usage_cost("other", {"prompt_tokens": 500_000, "completion_tokens": 500_000}) == 1.5
    assert usage_cost("unlisted", TokenUsage(1, 1, 1)) is None  # unknown is not free
    set_model_prices({"*": (1.0, 1.0)})
    assert usage_cost("unlisted", TokenUsage(500_000, 500_000, 1)) == 1.0
    assert usage_cost("x", TokenUsage(10, 10, 1), prices={"x": (10.0, 10.0)}) == pytest.approx(2e-4)
    set_model_prices({"only": (1.0, 1.0)}, replace=True)
    assert model_price("judge-model") is None


@pytest.mark.parametrize(
    "prices",
    [
        {"m": (1.0,)},
        {"m": (-1.0, 1.0)},
        {"m": ("1", "2")},
        {"m": {"input": 1.0}},
        {"m": {"input": 1.0, "output": 1.0, "cached": 0.1}},
        {"": (1.0, 1.0)},
        {"m": (float("nan"), 1.0)},
    ],
)
def test_malformed_prices_are_refused(prices):
    with pytest.raises(ValueError):
        set_model_prices(prices)


def test_provider_usage_carries_cost_once_a_price_is_known():
    provider = _Scripted([score(8)])
    provider.complete("q")
    assert provider.last_usage.cost_usd is None and provider.usage.cost_usd is None
    set_model_prices({"judge-model": (10.0, 100.0)})
    provider.complete("q")
    assert provider.last_usage.cost_usd == pytest.approx(100 * 10e-6 + 10 * 100e-6)
    assert provider.usage.cost_usd == pytest.approx(0.002)
    assert provider.usage.calls == 2


def test_judge_cost_reaches_the_evaluation_report():
    set_model_prices({"judge-model": (10.0, 100.0)})
    judge = LLMJudge(_Scripted([score(8)]))
    harness = EvaluationHarness([judge.as_metric("quality")])
    rows = [Example(inputs=f"q{i}", expected=None) for i in range(5)]
    report = harness.evaluate(lambda text: text, GoldenDataset(rows))
    assert report.usage["judge_cost_usd"] == pytest.approx(5 * 0.002)
    assert report.usage["judge_input_tokens"] == 500


def test_every_grading_of_a_row_reaches_the_evaluation_report():
    """With ``samples=3`` only the last of the three gradings was counted."""
    set_model_prices({"judge-model": (10.0, 100.0)})
    provider = _Scripted([score(6), "no verdict here", score(8)])
    metric = LLMJudge(provider, samples=3).as_metric("quality")
    rows = GoldenDataset([Example(inputs=f"q{i}", expected=None) for i in range(2)])
    report = EvaluationHarness([metric]).evaluate(lambda text: text, rows)
    assert provider.calls == 6
    assert report.usage["judge_cost_usd"] == pytest.approx(6 * 0.002)
    assert (report.usage["judge_input_tokens"], report.usage["judge_output_tokens"]) == (600, 60)
    assert [row.usage["judge_input_tokens"] for row in report.results] == [300, 300]


def test_a_metric_that_grades_twice_is_charged_for_both():
    judge = LLMJudge(_Scripted([score(8)]))

    def twice(output, expected):
        return (judge.score("helpful?", output).score + judge.score("polite?", output).score) / 2

    twice.judge = judge
    rows = GoldenDataset([Example(inputs="q", expected=None)])
    report = EvaluationHarness([twice]).evaluate(lambda text: text, rows)
    assert report.usage["judge_input_tokens"] == 200


def test_a_verdict_carries_its_own_usage_and_leaves_the_count_so_far_alone():
    provider = _Scripted([score(8), RuntimeError("overloaded"), score(6)])
    provider._reset_thread_usage()
    provider.complete("something else")
    judge = LLMJudge(provider, retry=RetryPolicy(attempts=1))
    with pytest.raises(RuntimeError, match="overloaded"):
        judge.score("q", "a", propagate_transient=True)
    assert provider._thread_usage().calls == 2  # the grading that failed was paid for as well
    assert judge.score("q", "a").usage.calls == 1
    assert provider._thread_usage().calls == 3


def test_a_grading_that_reports_no_usage_leaves_the_count_so_far_alone():
    provider = _Scripted([score(8)])
    provider._reset_thread_usage()
    provider._record_usage(100, 10)
    with provider._own_usage():
        assert provider._thread_usage() is None
    assert provider._thread_usage().input_tokens == 100


def test_every_grading_counts_towards_an_optimisers_budget():
    """A proposer that asks a judge with ``samples=3``: one call to it costs three."""
    set_model_prices({"judge-model": (10.0, 100.0)})
    provider = _Scripted([score(8)])
    judge = LLMJudge(provider, samples=3)

    class Graded(Proposer):
        def supports(self, parameter):
            return True

        def propose(self, ctx):
            ctx.metered(judge).score("q", "a")
            return ["p1"]

    values = {"prompt": "p0"}
    agent = OptimizableAgent(
        lambda q: values["prompt"],
        parameters=[
            Parameter(
                name="prompt",
                kind=ParameterKind.PROMPT,
                getter=lambda: values["prompt"],
                setter=lambda value: values.__setitem__("prompt", value),
            )
        ],
    )
    rows = GoldenDataset([Example(inputs=f"q{i}", expected="p1") for i in range(4)])
    result = CoordinateAscentOptimizer(
        EvaluationHarness([exact_match()]), proposers=[Graded()], rounds=1
    ).optimize(agent, rows)
    assert provider.calls == 3 * result.usage["proposer_calls"]
    assert result.usage["proposer_cost_usd"] == pytest.approx(provider.calls * 0.002)


def test_a_token_only_agent_result_gets_a_cost():
    result = {
        "output": "x",
        "model": "agent-model",
        "usage": {"input_tokens": 2000, "output_tokens": 500},
    }
    assert "cost_usd" not in extract_usage(result)
    set_model_prices({"agent-model": (1.0, 2.0)})
    assert extract_usage(result)["cost_usd"] == pytest.approx(0.003)
    reported = {"output": "x", "usage": {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.5}}
    assert extract_usage(reported)["cost_usd"] == 0.5  # a reported cost wins


# -- rate limiting -------------------------------------------------------------


class _Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def test_request_limit_allows_a_burst_then_spaces_calls():
    clock = _Clock()
    limiter = RateLimiter(requests_per_minute=60, clock=clock.time, sleep=clock.sleep)
    assert [limiter.acquire() for _ in range(60)] == [0.0] * 60  # a minute's allowance
    assert limiter.acquire() == pytest.approx(1.0)  # then one a second
    assert limiter.acquire() == pytest.approx(1.0)
    clock.now += 30
    assert [limiter.acquire() for _ in range(30)] == [0.0] * 30
    assert limiter.waited == pytest.approx(2.0)


def test_token_limit_makes_later_calls_wait_for_the_bucket():
    clock = _Clock()
    limiter = RateLimiter(tokens_per_minute=6000, clock=clock.time, sleep=clock.sleep)
    assert limiter.acquire() == 0.0
    limiter.record_tokens(9000)  # 3000 over: 30s to get back above zero at 100/s
    waited = limiter.acquire()
    assert waited == pytest.approx(30.01, abs=0.02)
    assert limiter.acquire() == 0.0


@pytest.mark.parametrize("value", [0, -5, float("inf"), True, "60"])
def test_rate_limits_must_be_positive_numbers(value):
    with pytest.raises(ValueError):
        RateLimiter(requests_per_minute=value)


def test_a_provider_waits_on_its_limiter_and_debits_tokens():
    clock = _Clock()
    limiter = RateLimiter(
        requests_per_minute=2, tokens_per_minute=1000, clock=clock.time, sleep=clock.sleep
    )
    provider = _Scripted([score(8)], rate_limiter=limiter)
    provider.complete("q")
    provider.complete("q")
    assert clock.sleeps == []
    provider.complete("q")  # the third call in the minute waits for a request slot
    assert clock.sleeps and clock.sleeps[0] == pytest.approx(30.0)
    shared = _Scripted([score(8)], rate_limiter=limiter)
    assert shared.rate_limiter is provider.rate_limiter
    with pytest.raises(ValueError, match="not both"):
        _Scripted([score(8)], rate_limiter=limiter, requests_per_minute=5)
    assert _Scripted([score(8)], requests_per_minute=5).rate_limiter.requests_per_minute == 5


def test_the_limiter_is_safe_under_threads():
    limiter = RateLimiter(requests_per_minute=6000)
    provider = _Scripted([score(8)], rate_limiter=limiter)
    threads = [threading.Thread(target=provider.complete, args=("q",)) for _ in range(50)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert provider.usage.calls == 50
    assert 5950 <= limiter._requests < 6000  # 50 debited, a little refilled since


# -- native async --------------------------------------------------------------


class _AsyncAnthropicMessages:
    def __init__(self):
        self.seen = None

    async def create(self, *, model, max_tokens, messages, system=None):
        self.seen = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": messages,
            "system": system,
        }
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="async answer")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=4, output_tokens=6),
        )


def test_anthropic_acomplete_uses_the_async_client_not_a_thread():
    messages = _AsyncAnthropicMessages()
    main_thread = threading.get_ident()
    seen_threads = []
    original = messages.create

    async def create(**kwargs):
        seen_threads.append(threading.get_ident())
        return await original(**kwargs)

    messages.create = create
    provider = AnthropicProvider(async_client=SimpleNamespace(messages=messages))
    assert asyncio.run(provider.acomplete("q", system="s")) == "async answer"
    assert seen_threads == [main_thread]
    assert messages.seen["system"] == "s" and messages.seen["messages"][0]["content"] == "q"
    assert provider.last_usage.output_tokens == 6


class _AsyncOpenAICompletions:
    def __init__(self):
        self.calls = []

    async def create(self, *, model, messages, max_completion_tokens=None, temperature=None):
        self.calls.append({"model": model, "messages": messages, "temperature": temperature})
        if temperature is not None:
            raise ValueError(
                "Unsupported value: 'temperature' does not support 0.0 with this model"
            )
        message = SimpleNamespace(content="async hi", refusal=None)
        choice = SimpleNamespace(message=message, finish_reason="stop")
        usage = SimpleNamespace(prompt_tokens=2, completion_tokens=3)
        return SimpleNamespace(choices=[choice], usage=usage)


def test_openai_acomplete_recovers_from_a_rejected_parameter_like_the_sync_path():
    completions = _AsyncOpenAICompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    provider = OpenAIProvider("some-model", async_client=client)
    assert asyncio.run(provider.acomplete("q")) == "async hi"
    assert [call["temperature"] for call in completions.calls] == [0.0, None]
    assert asyncio.run(provider.acomplete("q")) == "async hi"
    assert completions.calls[-1]["temperature"] is None  # remembered
    assert provider.usage.calls == 2


def test_acomplete_falls_back_to_a_thread_when_only_a_sync_client_was_given():
    def create(*, model, max_tokens, messages, system=None):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="sync answer")],
            stop_reason="end_turn",
            usage=None,
        )

    provider = AnthropicProvider(client=SimpleNamespace(messages=SimpleNamespace(create=create)))
    assert asyncio.run(provider.acomplete("q")) == "sync answer"


# -- config --------------------------------------------------------------------


def make_config(judge):
    return {
        "target": {"entrypoint": "tests.test_judge_reliability_and_cost:agent"},
        "dataset": {"path": "golden.jsonl"},
        "judge": judge,
    }


def agent(text):
    return text


def test_reliability_options_can_be_set_from_a_training_config(tmp_path):
    cache_path = str(tmp_path / "verdicts.jsonl")
    config = parse_training_config(
        make_config(
            {
                "provider": "echo",
                "samples": 3,
                "cache": cache_path,
                "requests_per_minute": 120,
                "tokens_per_minute": 50000,
            }
        )
    )
    judge = build_judge(config.judge)
    assert judge.samples == 3 and judge.cache.path == cache_path
    limiter = judge.complete.rate_limiter
    assert (limiter.requests_per_minute, limiter.tokens_per_minute) == (120, 50000)


@pytest.mark.parametrize(
    "judge",
    [
        {"provider": "echo", "samples": 0},
        {"provider": "echo", "samples": 2.5},
        {"provider": "echo", "cache": 3},
        {"provider": "echo", "requests_per_minute": 0},
        {"provider": "echo", "tokens_per_minute": "lots"},
    ],
)
def test_bad_reliability_options_are_config_errors(judge):
    with pytest.raises(TrainingConfigError):
        parse_training_config(make_config(judge))
