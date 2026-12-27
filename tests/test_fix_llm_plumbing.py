"""Regression tests for the LLM-plumbing review fixes.

Providers, the judge, retry, metrics, extractors, training config,
introspection, baseline comparison and API keys. Each test names the failure it
pins.
"""

from __future__ import annotations

import asyncio
import http.client
import logging
import re
import sys
import traceback
import types
from types import SimpleNamespace

import pytest

from adapt_agent.core.messages import Message
from adapt_agent.exceptions import FatalEvaluationError
from adapt_agent.optimization import reporting
from adapt_agent.optimization._credentials import read_key, refused_header
from adapt_agent.optimization.config import (
    TrainingConfigError,
    attr_getter_setter,
    build_harness,
    build_judge,
    build_target,
    load_training_config,
    parse_training_config,
)
from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.evals import evaluate_agent
from adapt_agent.optimization.evaluation import EvaluationHarness
from adapt_agent.optimization.extractors import extract_output_payload, extract_output_text
from adapt_agent.optimization.introspection import introspect
from adapt_agent.optimization.introspection import register as register_introspector
from adapt_agent.optimization.judge import JudgeVerdict, LLMJudge
from adapt_agent.optimization.metrics import (
    MAX_ROW_PATTERN_INPUT,
    Metric,
    check_untrusted_pattern,
    checks,
    contains,
    exact_match,
    field_match,
    levenshtein,
    levenshtein_ratio,
    regex_match,
    token_f1,
)
from adapt_agent.optimization.providers import (
    AnthropicProvider,
    AzureOpenAIProvider,
    BedrockProvider,
    CallableProvider,
    CohereProvider,
    EchoProvider,
    EmptyResponseError,
    GeminiProvider,
    GroqProvider,
    HuggingFaceProvider,
    MistralProvider,
    OpenAIProvider,
    OpenRouterProvider,
    ProviderResponseError,
    RefusedResponseError,
    TogetherProvider,
    TruncatedResponseError,
)
from adapt_agent.optimization.retry import RetryPolicy
from adapt_agent.optimization.target import OptimizableAgent


def const(text):
    return lambda prompt, system=None: text


def example(expected="x", **metadata):
    return Example(inputs="q", expected=expected, metadata=metadata)


# -- providers: stop reasons, token limits, usage, timeouts --------------------


class _Bedrock:
    def __init__(self, text="hi", stop="end_turn", usage=None):
        self.text, self.stop, self.usage, self.last = text, stop, usage, None

    def converse(self, **kwargs):
        self.last = kwargs
        out = {"output": {"message": {"content": [{"text": self.text}]}}, "stopReason": self.stop}
        if self.usage:
            out["usage"] = self.usage
        return out


@pytest.mark.parametrize(
    ("stop", "error"),
    [
        ("max_tokens", TruncatedResponseError),
        ("model_context_window_exceeded", TruncatedResponseError),
        ("content_filtered", RefusedResponseError),
        ("guardrail_intervened", RefusedResponseError),
        ("malformed_model_output", ProviderResponseError),
    ],
)
def test_bedrock_stop_reasons_are_not_returned_as_answers(stop, error):
    with pytest.raises(error):
        BedrockProvider(client=_Bedrock("partial", stop)).complete("p")


def test_bedrock_blank_text_is_empty_and_usage_is_recorded():
    with pytest.raises(EmptyResponseError):
        BedrockProvider(client=_Bedrock("  ")).complete("p")
    provider = BedrockProvider(client=_Bedrock("ok", usage={"inputTokens": 7, "outputTokens": 3}))
    assert provider.complete("p") == "ok"
    assert provider.usage.input_tokens == 7 and provider.usage.output_tokens == 3


class _Cohere:
    def __init__(self, text="hi", finish="COMPLETE"):
        self.text, self.finish, self.last = text, finish, None

    def chat(self, **kwargs):
        self.last = kwargs
        return SimpleNamespace(
            message=SimpleNamespace(content=self.text),
            finish_reason=self.finish,
            usage=SimpleNamespace(tokens=SimpleNamespace(input_tokens=5, output_tokens=2)),
        )


def test_cohere_sends_max_tokens_and_reports_truncation():
    client = _Cohere()
    provider = CohereProvider(client=client, max_tokens=123)
    assert provider.complete("p") == "hi"
    assert client.last["max_tokens"] == 123
    assert provider.usage.input_tokens == 5 and provider.usage.output_tokens == 2
    with pytest.raises(TruncatedResponseError):
        CohereProvider(client=_Cohere("cut off", "MAX_TOKENS")).complete("p")


def test_gemini_defaults_leave_room_for_thinking_tokens():
    assert GeminiProvider.default_max_tokens >= 32768
    assert GeminiProvider(client=object()).temperature is None


@pytest.mark.parametrize("bad", [0, -1, "30", True])
def test_provider_timeout_must_be_a_positive_number(bad):
    with pytest.raises(ValueError):
        EchoProvider(timeout=bad)


def test_provider_timeout_is_kept_and_usage_is_tracked_per_thread():
    provider = EchoProvider(timeout=12.5)
    assert provider.timeout == 12.5
    provider._reset_thread_usage()
    provider._record_usage(3, 4)
    mine = provider._thread_usage()
    assert (mine.input_tokens, mine.output_tokens) == (3, 4)


# -- retry: a deadline bounds the whole call -----------------------------------


def test_retry_policy_deadline_stops_retrying_and_caps_the_sleep():
    policy = RetryPolicy(attempts=5, deadline=10.0, is_transient=lambda exc: True)
    err = TimeoutError("slow")
    assert policy.should_retry(err, 1, elapsed=2.0) is True
    assert policy.should_retry(err, 1, elapsed=10.0) is False
    assert policy.delay_for(err, 1, elapsed=9.5) <= 0.5 + 1e-9
    # Without `elapsed` (older callers) the policy behaves as before.
    assert policy.should_retry(err, 1) is True
    with pytest.raises(ValueError):
        RetryPolicy(deadline=0)


def test_judge_honours_the_retry_deadline():
    import time

    calls = []

    def flaky(prompt, system=None):
        calls.append(1)
        time.sleep(0.03)
        raise TimeoutError("slow")

    policy = RetryPolicy(attempts=5, initial_backoff=0.0, jitter=0.0, deadline=0.01)
    verdict = LLMJudge(flaky, retry=policy).score("q", "a")
    assert len(calls) == 1  # the first failure is already past the deadline
    assert verdict.metadata.get("error") is True


# -- judge: fatal errors, parsing, structured downgrade, usage -----------------


def test_judge_verdict_carries_usage_slot():
    assert JudgeVerdict(score=1.0, passed=True, reasoning="").usage is None

    class Metered(EchoProvider):
        def complete(self, prompt, **overrides):
            self._record_usage(11, 4)
            return super().complete(prompt, **overrides)

    verdict = LLMJudge(Metered(template='{"score": 9}')).score("q", "a")
    assert verdict.score == pytest.approx(0.9)
    assert (verdict.usage.input_tokens, verdict.usage.output_tokens) == (11, 4)


def test_a_boolean_score_is_not_a_grade():
    verdict = LLMJudge(const('{"score": true}'), on_error=0.0).score("q", "a")
    assert verdict.score == 0.0 and verdict.metadata.get("error") is True


def test_whole_reply_json_without_a_score_is_unparseable():
    for reply in ("[10]", '{"rating": 10}', "10 20"):
        verdict = LLMJudge(const(reply), on_error=0.0).score("q", "a")
        assert verdict.score == 0.0, reply


class _BadRequest(Exception):
    status_code = 400


def test_only_a_schema_rejection_downgrades_structured_output():
    from adapt_agent.optimization.judge import is_structured_output_rejection

    assert is_structured_output_rejection(_BadRequest("output_config.format is not supported"))
    assert is_structured_output_rejection(_BadRequest("unknown parameter: response_format"))
    # An oversize prompt is a 400 too; it must not switch the run to free-text parsing.
    assert not is_structured_output_rejection(_BadRequest("prompt is too long: 250000 tokens"))
    assert not is_structured_output_rejection(ValueError("response_format"))


def test_check_ready_surfaces_a_missing_sdk_before_the_run():
    class NeedsSdk(EchoProvider):
        def _get_client(self):
            raise ImportError("No module named 'vendor_sdk'")

    judge = LLMJudge(NeedsSdk())
    with pytest.raises(ImportError) as raised:
        judge.check_ready()
    assert raised.value.adapt_fatal is True

    ran = []

    def agent(question):
        ran.append(question)
        return "a"

    with pytest.raises(ImportError):
        evaluate_agent(agent, [{"input": "q", "expected": "a"}], judge=judge)
    assert ran == []  # the agent was never run against a judge that cannot grade
    LLMJudge(const("7")).check_ready()  # nothing to check for a plain callable


# -- extractors: only the assistant's final turn is the answer -----------------


def test_a_user_message_is_never_the_answer():
    only_user = [{"role": "user", "content": "What is 2+2?"}]
    assert extract_output_text(only_user) == ""
    assert extract_output_text({"messages": only_user}) == ""


def test_an_empty_final_assistant_turn_is_an_empty_output():
    history = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "let me look that up"},
        {"role": "assistant", "content": ""},
        {"role": "tool", "content": "tool result: 42"},
    ]
    assert extract_output_text(history) == ""


def test_langchain_style_messages_use_type_and_skip_tools():
    msg = lambda kind, text: SimpleNamespace(type=kind, content=text)  # noqa: E731
    history = [msg("human", "q"), msg("ai", "the answer"), msg("tool", "raw tool dump")]
    assert extract_output_text(history) == "the answer"
    assert extract_output_text([msg("human", "q"), msg("tool", "raw tool dump")]) == ""


def test_claude_error_result_yields_no_answer():
    class AssistantMessage:
        def __init__(self, text):
            self.content = [SimpleNamespace(text=text)]

    stream = [
        AssistantMessage("I will start by listing the files"),
        SimpleNamespace(subtype="error_max_turns", result=None, is_error=True),
    ]
    assert extract_output_text(stream) == ""
    assert extract_output_payload(stream) == ""
    ok = [AssistantMessage("working"), SimpleNamespace(subtype="success", result="done")]
    assert extract_output_text(ok) == "done"


def test_role_filtering_leaves_plain_records_alone():
    class Model:  # a record class whose *name* looks like a role
        def __init__(self, lane):
            self.lane = lane

    rows = [Model("A"), Model("B")]
    assert extract_output_text(rows) == rows
    assert extract_output_text(["first", "second"]) == "second"


# -- metrics: dataset-supplied regexes, unlabelled rows, edit distance ---------


@pytest.mark.parametrize(
    "pattern",
    [
        r"(a+)+$",
        r"(a|aa)+$",
        r"\d+\d+\d+x",
        r"a*a*a*b",
        r"(?:a?){30}a{30}",
        r"(a+)\1",
        r".*.*x",
        r"\w+\d+",
    ],
)
def test_backtracking_row_patterns_are_refused(pattern):
    with pytest.raises(ValueError):
        check_untrusted_pattern(pattern)


@pytest.mark.parametrize(
    "pattern,matching,other",
    [
        (r"\d+", "order 42", "no digits"),
        (r"\d+\.\d+", "pi is 3.14", "pi is 3"),
        (r"\s*\d+", "  7", "seven"),
        (r"(ab){2}", "xababx", "xabx"),
        (r"^yes|no$", "yes, fine", "maybe"),
    ],
)
def test_ordinary_row_patterns_still_work(pattern, matching, other):
    assert check_untrusted_pattern(pattern) is None
    metric = regex_match()
    assert metric(matching, pattern) == 1.0
    assert metric(other, pattern) == 0.0


def test_row_supplied_pattern_is_screened_and_input_is_bounded():
    metric = checks()
    with pytest.raises(ValueError):
        metric("aaaa", "x", example(check={"name": "regex_match", "pattern": r"(a+)+$"}))
    safe = example(check={"name": "regex_match", "pattern": r"\d+"})
    assert metric("order 42", "x", safe) == 1.0
    if "regex" not in sys.modules:
        with pytest.raises(ValueError):
            metric("1" * (MAX_ROW_PATTERN_INPUT + 1), "x", safe)
    # A pattern the *author* writes in code is trusted, as before.
    assert regex_match(r"(a+)+$")("aaa", None) == 1.0


def test_only_regex_checks_may_carry_a_row_pattern():
    with pytest.raises(ValueError):
        checks()("x", "x", example(check={"name": "contains", "pattern": "x"}))


@pytest.mark.parametrize("metric", [exact_match(), contains(), token_f1(), levenshtein_ratio()])
def test_reference_metrics_refuse_an_unlabelled_row(metric):
    """An unlabelled row used to score 0.0 (or 1.0 against an empty output).

    That reads as a result rather than as a hole in the dataset.
    """
    with pytest.raises(ValueError, match="expected"):
        metric("anything", None)


def test_exact_match_does_not_equate_punctuation_only_strings():
    assert exact_match()("?", "") == 0.0
    assert exact_match()("", "") == 1.0


def test_field_match_treats_an_explicit_null_field_as_a_label():
    metric = field_match("lane")
    assert metric({"lane": None}, {"lane": None}) == 1.0
    assert metric({"lane": "A"}, {"lane": None}) == 0.0
    with pytest.raises(ValueError):
        metric({"lane": "A"}, None)


def test_levenshtein_stays_bounded_on_long_inputs_and_never_flatters():
    import random

    rng = random.Random(0)
    for _ in range(50):
        a = "".join(rng.choice("ab") for _ in range(rng.randint(0, 30)))
        b = "".join(rng.choice("ab") for _ in range(rng.randint(0, 30)))
        exact = levenshtein(a, b)
        assert levenshtein(a, b, max_cells=40) >= exact  # banded: never an under-estimate
    long_a, long_b = "a" * 20_000, "a" * 19_990 + "b" * 10
    assert levenshtein(long_a, long_b) == 10  # shared prefix is stripped, not tabulated
    assert 0.99 < levenshtein_ratio()(long_a, long_b) < 1.0


# -- training config -----------------------------------------------------------


def make_config(**overrides):
    base = {
        "target": {"entrypoint": "tests.test_fix_llm_plumbing:echo_agent"},
        "dataset": {"path": "golden.jsonl"},
    }
    base.update(overrides)
    return base


def echo_agent(text):
    return text


@pytest.mark.parametrize(
    ("section", "body", "hint"),
    [
        ("optimizer", {"max_eval": 5}, "max_evals"),
        ("dataset", {"path": "g.jsonl", "expected_keys": "y"}, "expected_key"),
        ("target", {"entrypoint": "m:f", "componets": {}}, "components"),
    ],
)
def test_unknown_config_keys_are_refused_with_a_suggestion(section, body, hint):
    with pytest.raises(TrainingConfigError, match=hint):
        parse_training_config(make_config(**{section: body}))


def test_unknown_top_level_and_parameter_keys_are_refused():
    with pytest.raises(TrainingConfigError, match="optimizer"):
        parse_training_config(make_config(optimiser={"max_evals": 5}))
    bad = {"name": "p", "kind": "hyperparam", "atr": "x"}
    with pytest.raises(TrainingConfigError, match="attr"):
        parse_training_config(make_config(parameters=[bad]))
    parse_training_config(make_config(**{"x-notes": "free-form"}))  # extension keys are allowed


@pytest.mark.parametrize(
    "optimizer",
    [
        {"max_evals": 0},
        {"max_evals": "lots"},
        {"max_evals": 2.5},
        {"alpha": 1.5},
        {"alpha": 0},
        {"holdout_fraction": 1.0},
        {"repeats": 0},
        {"min_improvement": "x"},
        {"suggest_tools": "yes"},
    ],
)
def test_out_of_range_optimizer_numbers_are_config_errors(optimizer):
    with pytest.raises(TrainingConfigError):
        parse_training_config(make_config(optimizer=optimizer))


@pytest.mark.parametrize(
    "judge",
    [
        {"provider": "echo", "scale": "ten"},
        {"provider": "echo", "pass_threshold": 6},
        {"provider": "echo", "timeout": 0},
        {"provider": "echo", "temperature": -1},
        ["echo"],
    ],
)
def test_bad_judge_values_are_config_errors(judge):
    with pytest.raises(TrainingConfigError):
        parse_training_config(make_config(judge=judge))


def test_judge_as_a_string_is_a_provider_shorthand():
    config = parse_training_config(make_config(judge="echo"))
    assert config.judge is not None and config.judge.provider == "echo"
    harness = build_harness(config, build_judge(config.judge))
    assert harness.primary_metric == "quality"


def test_judge_provider_options_work_for_plain_providers_and_system_is_ignored(caplog):
    raw = {
        "provider": "echo",
        "temperature": 0.2,
        "max_tokens": 50,
        "timeout": 9,
        "retry_deadline": 45,
        "system": "be nice",
    }
    with caplog.at_level(logging.WARNING, logger="adapt_agent.optimization.config"):
        config = parse_training_config(make_config(judge=raw))
    assert "judge.system has no effect" in caplog.text
    judge = build_judge(config.judge)
    provider = judge.complete
    assert (provider.temperature, provider.max_tokens, provider.timeout) == (0.2, 50, 9.0)
    assert provider.system is None
    assert judge.retry.deadline == 45.0


def test_metric_alias_is_not_passed_to_the_metric_factory():
    spec = {"name": "field_match", "field": "lane", "as": "lane_ok"}
    config = parse_training_config(make_config(metrics=[spec]))
    harness = build_harness(config, None)
    assert harness.primary_metric == "lane_ok"
    with pytest.raises(TrainingConfigError, match="as"):
        parse_training_config(make_config(metrics=[{"name": "exact_match", "as": ""}]))


def test_dataset_paths_resolve_beside_the_config_file(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "golden.jsonl").write_text('{"input": "a", "expected": "a"}\n')
    (project / "train.json").write_text(
        '{"target": {"entrypoint": "m:f"}, '
        '"dataset": {"path": "golden.jsonl", "val_path": "elsewhere.jsonl"}}'
    )
    monkeypatch.chdir(tmp_path)  # not the config's directory
    config = load_training_config(project / "train.json")
    assert config.dataset.path == str(project / "golden.jsonl")
    assert config.dataset.val_path == "elsewhere.jsonl"  # not beside the config: CWD, as before


class _Component:
    def __init__(self):
        self.threshold = 0.5
        self._frozen = 1

    @property
    def frozen(self):
        return self._frozen

    @frozen.setter
    def frozen(self, value):
        pass  # swallows the write


def test_a_misspelt_attr_fails_at_bind_time_with_a_suggestion():
    with pytest.raises(TrainingConfigError, match="threshold"):
        attr_getter_setter(_Component(), "treshold")
    with pytest.raises(TrainingConfigError, match="no attribute 'missing'"):
        attr_getter_setter(SimpleNamespace(inner=_Component()), "missing.threshold")


def test_a_swallowed_write_is_reported_not_scored():
    component = _Component()
    getter, setter = attr_getter_setter(component, "threshold")
    setter(0.9)
    assert getter() == 0.9
    _, frozen_setter = attr_getter_setter(component, "frozen")
    frozen_setter(1)  # writing the current value is not an error
    frozen_setter(2)  # one direction only could be a clamp: a warning
    with pytest.raises(TrainingConfigError, match="no effect"):
        frozen_setter(0)  # both directions swallowed: the write does nothing


def test_an_optimizable_agent_entrypoint_keeps_its_parameters(monkeypatch):
    from adapt_agent.optimization.parameters import Parameter, ParameterKind

    state = {"style": "terse"}
    param = Parameter(
        name="style",
        kind=ParameterKind.PROMPT,
        value="terse",
        candidates=["terse", "long"],
        getter=lambda: state["style"],
        setter=lambda value: state.__setitem__("style", value),
    )
    module = types.ModuleType("fix_llm_agent_module")
    module.agent = OptimizableAgent(lambda text: text, parameters=[param])
    monkeypatch.setitem(sys.modules, "fix_llm_agent_module", module)
    config = parse_training_config(make_config(target={"entrypoint": "fix_llm_agent_module:agent"}))
    target = build_target(config)
    assert [p.name for p in target.parameters] == ["style"]
    assert target.run("hello") == "hello"


# -- introspection -------------------------------------------------------------


def test_a_failing_or_empty_introspector_is_logged(caplog):
    class Odd:
        pass

    def boom(obj):
        raise AttributeError("framework moved 'instructions'")

    register_introspector("fix_llm_odd", lambda obj: isinstance(obj, Odd), boom)
    try:
        with caplog.at_level(logging.WARNING, logger="adapt_agent.optimization.introspection"):
            assert introspect(Odd(), component="writer") == []
        assert "fix_llm_odd" in caplog.text and "framework moved" in caplog.text
        assert "no tunable parameters" in caplog.text
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="adapt_agent.optimization.introspection"):
            assert introspect(object()) == []
        assert caplog.text == ""  # an unrecognised object is not worth a warning
    finally:
        from adapt_agent.optimization import introspection

        introspection._REGISTRY[:] = [e for e in introspection._REGISTRY if e[0] != "fix_llm_odd"]
        introspection._REGISTERED_NAMES.discard("fix_llm_odd")


# -- baseline comparison -------------------------------------------------------


def doc(rows, aggregate):
    return {
        "summary": {"aggregate": aggregate, "primary_metric": "m", "is_complete": True},
        "rows": [
            {"index": i, "id": rid, "scores": {"m": score}} for i, (rid, score) in enumerate(rows)
        ],
    }


def test_missing_baseline_rows_are_warned_about_and_can_fail_the_gate():
    baseline = doc([("a", 1.0), ("b", 0.0)], {"m": 0.5})
    current = doc([("a", 1.0)], {"m": 1.0})  # the failing row was deleted
    diff = reporting.compare_runs(current, baseline)
    assert diff.missing_rows == ["id:b"]
    assert any("missing from the current run" in w for w in diff.warnings)
    assert diff.has_regression is False
    strict = reporting.compare_runs(current, baseline, fail_on_missing=True)
    assert strict.has_regression is True
    assert strict.to_dict()["fail_on_missing"] is True


def test_duplicate_ids_are_flagged():
    baseline = doc([("a", 1.0), ("a", 0.0)], {"m": 0.5})
    diff = reporting.compare_runs(doc([("a", 1.0)], {"m": 1.0}), baseline)
    assert diff.duplicate_rows == ["id:a"]
    assert any("more than once" in w for w in diff.warnings)


def test_float_noise_is_not_a_regression_and_row_tolerance_is_separate():
    baseline = doc([("a", 0.8), ("b", 0.6)], {"m": 0.7})
    noisy = doc([("a", 0.8 - 1e-12), ("b", 0.6)], {"m": 0.7 - 1e-12})
    assert reporting.compare_runs(noisy, baseline).has_regression is False
    moved = doc([("a", 0.7), ("b", 0.7)], {"m": 0.7})
    assert reporting.compare_runs(moved, baseline).regressed_rows  # a row dropped
    relaxed = reporting.compare_runs(moved, baseline, tolerance=0.0, row_tolerance=0.2)
    assert relaxed.has_regression is False
    with pytest.raises(ValueError):
        reporting.compare_runs(moved, baseline, tolerance=-1)


def test_regex_flags_argument_still_defaults_to_ignorecase():
    assert regex_match(r"yes", flags=re.IGNORECASE)("YES", None) == 1.0


# -- API keys: a line break at the end, and errors that quote the header -------

KEY = "made-up-key-0123456789"


@pytest.mark.parametrize("found", [f"{KEY}\n", f"{KEY}\r\n", f"  {KEY}\t", KEY])
def test_white_space_around_a_key_is_dropped(monkeypatch, found):
    """A key read from a file, a mounted secret say, often ends in a line break."""
    monkeypatch.setenv("SOME_API_KEY", found)
    assert read_key(None, "SOME_API_KEY") == KEY
    assert read_key(found) == KEY


def test_the_first_key_that_is_set_is_used(monkeypatch):
    monkeypatch.setenv("EMPTY_API_KEY", "\n")
    monkeypatch.setenv("SOME_API_KEY", KEY)
    monkeypatch.delenv("NO_API_KEY", raising=False)
    assert read_key("given", "SOME_API_KEY") == "given"
    assert read_key(" ", "NO_API_KEY", "EMPTY_API_KEY", "SOME_API_KEY") == KEY
    assert read_key(None, "NO_API_KEY", "EMPTY_API_KEY") is None


def test_a_key_that_is_not_text_is_left_as_it_is():
    def fetched():
        return KEY

    assert read_key(fetched) is fetched
    assert read_key(True) is True


def stand_in_module(name, **contents):
    made = types.ModuleType(name)
    vars(made).update(contents)
    return made


MODEL = {"model": "m"}


@pytest.mark.parametrize(
    ("provider", "settings", "variable", "sdk", "client", "keyword"),
    [
        (AnthropicProvider, {}, "ANTHROPIC_API_KEY", "anthropic", "Anthropic", "api_key"),
        (OpenAIProvider, {}, "OPENAI_API_KEY", "openai", "OpenAI", "api_key"),
        (GroqProvider, MODEL, "GROQ_API_KEY", "openai", "OpenAI", "api_key"),
        (TogetherProvider, MODEL, "TOGETHER_API_KEY", "openai", "OpenAI", "api_key"),
        (OpenRouterProvider, MODEL, "OPENROUTER_API_KEY", "openai", "OpenAI", "api_key"),
        (AzureOpenAIProvider, MODEL, "AZURE_OPENAI_API_KEY", "openai", "AzureOpenAI", "api_key"),
        (GeminiProvider, {}, "GEMINI_API_KEY", "google.genai", "Client", "api_key"),
        (GeminiProvider, {}, "GOOGLE_API_KEY", "google.genai", "Client", "api_key"),
        (MistralProvider, {}, "MISTRAL_API_KEY", "mistralai.client", "Mistral", "api_key"),
        (CohereProvider, {}, "COHERE_API_KEY", "cohere", "ClientV2", "api_key"),
        (CohereProvider, {}, "CO_API_KEY", "cohere", "ClientV2", "api_key"),
        (HuggingFaceProvider, MODEL, "HF_TOKEN", "huggingface_hub", "InferenceClient", "token"),
        (
            HuggingFaceProvider,
            MODEL,
            "HUGGINGFACEHUB_API_TOKEN",
            "huggingface_hub",
            "InferenceClient",
            "token",
        ),
    ],
)
def test_every_provider_gives_its_sdk_the_key_alone(
    monkeypatch, provider, settings, variable, sdk, client, keyword
):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "COHERE_API_KEY", "CO_API_KEY", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    built = []

    def build(**given):
        built.append(given[keyword])
        return SimpleNamespace(**given)

    stand_in = stand_in_module(sdk, **{client: build})
    monkeypatch.setitem(sys.modules, sdk, stand_in)
    if sdk == "google.genai":
        monkeypatch.setitem(sys.modules, "google", stand_in_module("google", genai=stand_in))

    monkeypatch.setenv(variable, f"{KEY}\n")
    LLMJudge(provider(**settings)).check_ready()
    monkeypatch.delenv(variable)
    LLMJudge(provider(api_key=f"{KEY}\r\n", **settings)).check_ready()
    assert built == [KEY, KEY]


def refusal():
    """What http.client says of a header with a line break in it. Nothing is sent."""
    try:
        http.client.HTTPConnection("127.0.0.1", 9).request(
            "POST", "/", headers={"Authorization": f"Bearer {KEY}\n"}
        )
    except ValueError as exc:
        return exc
    raise AssertionError("the header was not refused")


def test_the_refusal_of_each_http_client_is_recognised():
    assert KEY in str(refusal())
    assert refused_header(refusal()) is not None

    h11 = pytest.importorskip("h11")  # what httpx, and so most of the SDKs, use
    with pytest.raises(h11.LocalProtocolError) as caught:
        h11.Request(method="POST", target="/", headers=[("authorization", f"Bearer {KEY}\n")])
    assert KEY in str(caught.value)
    assert refused_header(caught.value) is not None

    requests = pytest.importorskip("requests")
    for value in (f"Bearer {KEY}\n", f" {KEY}", f"Bearer {KEY}\n".encode()):
        with pytest.raises(requests.exceptions.InvalidHeader) as refused:
            requests.Request("POST", "http://x", headers={"Authorization": value}).prepare()
        assert KEY in str(refused.value)
        assert refused_header(refused.value) is not None


@pytest.mark.parametrize(
    "text",
    [
        "Connection error.",
        "401 Unauthorized: invalid API key",
        "Invalid value for the anthropic-beta header",
        "row 3 has an invalid header; value 7 was expected",
    ],
)
def test_another_error_is_not_taken_for_a_refused_header(text):
    assert refused_header(ValueError(text)) is None


def everything_shown(exc):
    """All that a report, a log or a traceback would show of ``exc``."""
    return f"{exc} {exc!r} {''.join(traceback.format_exception(exc))}"


def refused(*args, **kwargs):
    """As the Cohere, Mistral and Hugging Face SDKs do: the client's own error comes out."""
    raise refusal()


def refused_inside(*args, **kwargs):
    """As the OpenAI SDK does: its own error says nothing, and the cause quotes the header."""
    raise ConnectionError("Connection error.") from refusal()


async def arefused_inside(*args, **kwargs):
    refused_inside()


def openai_client(create):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


PROVIDER_CALLS = {
    "complete": lambda p: p.complete("hi"),
    "complete_json": lambda p: p.complete_json("hi", {"type": "object"}),
    "respond": lambda p: p.respond([Message.user("hi")]),
    "acomplete": lambda p: asyncio.run(p.acomplete("hi")),
    "arespond": lambda p: asyncio.run(p.arespond([Message.user("hi")])),
}


@pytest.mark.parametrize("call", PROVIDER_CALLS)
def test_no_call_of_a_provider_shows_the_header(call):
    provider = OpenAIProvider(
        "m", client=openai_client(refused_inside), async_client=openai_client(arefused_inside)
    )
    with pytest.raises(ValueError, match="The request was not sent") as caught:
        PROVIDER_CALLS[call](provider)
    assert KEY not in everything_shown(caught.value)
    assert caught.value.__cause__ is None and caught.value.__context__ is None


@pytest.mark.parametrize("call", PROVIDER_CALLS)
def test_any_other_error_of_a_provider_comes_out_as_it_is(call):
    error = ConnectionError("Connection error.")

    def fails(*args, **kwargs):
        raise error

    async def afails(*args, **kwargs):
        raise error

    provider = OpenAIProvider("m", client=openai_client(fails), async_client=openai_client(afails))
    with pytest.raises(ConnectionError) as caught:
        PROVIDER_CALLS[call](provider)
    assert caught.value is error


TWO_ROWS = GoldenDataset([Example("q1", "a"), Example("q2", "a")])

REFUSED_JUDGES = [
    refused,
    refused_inside,
    CallableProvider(refused),
    CallableProvider(refused_inside),
]


@pytest.mark.parametrize("complete", REFUSED_JUDGES)
def test_a_judge_whose_key_cannot_be_sent_says_so(complete, caplog):
    """An error verdict, which it used to return, reads as a low grade."""
    with caplog.at_level(logging.DEBUG), pytest.raises(ValueError) as caught:
        LLMJudge(complete).score("q", "a")
    assert "The request was not sent" in str(caught.value)
    assert KEY not in everything_shown(caught.value) + caplog.text


@pytest.mark.parametrize("complete", REFUSED_JUDGES)
def test_a_judge_whose_key_cannot_be_sent_stops_the_evaluation(complete, caplog):
    answered = []
    harness = EvaluationHarness([LLMJudge(complete).as_metric()])
    with caplog.at_level(logging.DEBUG), pytest.raises(FatalEvaluationError) as caught:
        harness.evaluate(lambda q: answered.append(q) or "a", TWO_ROWS)
    assert "The request was not sent" in str(caught.value)
    assert KEY not in everything_shown(caught.value) + caplog.text
    assert answered == ["q1"]


def test_so_does_a_metric_of_your_own_whose_key_cannot_be_sent(caplog):
    harness = EvaluationHarness([Metric(name="mine", fn=refused_inside)])
    with caplog.at_level(logging.DEBUG), pytest.raises(FatalEvaluationError) as caught:
        harness.evaluate(lambda q: "a", TWO_ROWS)
    assert KEY not in everything_shown(caught.value) + caplog.text


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_report_does_not_show_the_header_of_an_agents_request(asynchronous, caplog):
    async def aagent(question):
        return refused()

    harness = EvaluationHarness([exact_match()])
    with caplog.at_level(logging.DEBUG):
        if asynchronous:
            report = asyncio.run(harness.aevaluate(aagent, TWO_ROWS))
        else:
            report = harness.evaluate(refused, TWO_ROWS)
    errors = [row.error for row in report.results]
    assert len(errors) == 2
    assert all(error.startswith("The request was not sent") for error in errors)
    written = reporting.to_json(report) + reporting.to_junit(report)
    assert "The request was not sent" in written
    assert KEY not in written + caplog.text + repr(report)
