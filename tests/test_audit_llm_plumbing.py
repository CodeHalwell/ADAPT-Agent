"""Regression tests for the second review pass over the LLM plumbing.

Config validation that used to wait for a run, the judge's verdict parser, the
row-regex screen, provider defaults and credentials, Gemini finish reasons,
``compare_runs`` gates, and the "not applicable" contract for unlabelled rows.
"""

from __future__ import annotations

import logging
import re
import time
from types import SimpleNamespace

import pytest

from adapt_agent.optimization import metrics as metrics_module
from adapt_agent.optimization import providers as providers_module
from adapt_agent.optimization.config import (
    TrainingConfigError,
    attr_getter_setter,
    parse_training_config,
)
from adapt_agent.optimization.dataset import Example, GoldenDataset
from adapt_agent.optimization.evaluation import EvaluationHarness
from adapt_agent.optimization.judge import LLMJudge
from adapt_agent.optimization.metrics import (
    MetricNotApplicable,
    check_untrusted_pattern,
    exact_match,
    token_f1,
)
from adapt_agent.optimization.providers import (
    AnthropicProvider,
    GeminiProvider,
    GroqProvider,
    MistralProvider,
    OpenRouterProvider,
    ProviderResponseError,
    TogetherProvider,
)
from adapt_agent.optimization.reporting import compare_runs

# -- training config: static checks happen at parse time -----------------------


def make_config(**overrides):
    base = {
        "target": {
            "entrypoint": "tests.test_audit_llm_plumbing:agent",
            "components": {"bot": "tests.test_audit_llm_plumbing:agent"},
        },
        "dataset": {"path": "golden.jsonl"},
    }
    base.update(overrides)
    return base


def agent(text):
    return text


def parameter(**overrides):
    spec = {"name": "bot.k", "kind": "hyperparam", "component": "bot", "attr": "k"}
    spec.update(overrides)
    return spec


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"judge": {"provider": "anthropc"}}, "did you mean 'anthropic'"),
        ({"metrics": ["exact_match"], "primary_metric": "exact"}, "did you mean 'exact_match'"),
        ({"judge": {"provider": "echo"}, "primary_metric": "exact_match"}, "not among"),
        ({"parameters": [parameter(component="bott")]}, "did you mean 'bot'"),
        ({"parameters": [parameter(bounds=[2, 1])]}, "low > high"),
        ({"parameters": [{"name": "k", "kind": "hyperparam", "component": "bot"}]}, "attr"),
        ({"parameters": [{"name": "k", "kind": "hyperparam", "attr": "k"}]}, "component"),
        ({"optimizer": {"detect_nondeterminism": True}}, "detect_nondeterminism"),
        ({"dataset": {"path": "golden.parquet"}}, "dataset format"),
        ({"dataset": {"path": "golden"}}, "dataset format"),
        ({"dataset": {"path": "golden.jsonl", "val_path": "val.txt"}}, "dataset format"),
        ({"dataset": {"path": "golden.txt", "format": "xml"}}, "dataset format"),
        ({"judge": {"provider": "echo", "temprature": 0}}, "did you mean 'temperature'"),
    ],
)
def test_static_config_mistakes_are_caught_by_parsing_alone(overrides, message):
    # ``--check`` only parses. Each of these used to surface when the run was
    # built -- after the judge client existed, or part-way through a search.
    with pytest.raises(TrainingConfigError, match=re.escape(message)):
        parse_training_config(make_config(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"optimizer": {"repeats": 2.7}},  # used to run with 2
        {"optimizer": {"repeats": True}},
        {"optimizer": {"seed": 1.5}},
        {"optimizer": {"seed": True}},
        {"optimizer": {"max_agent_calls": 10.5}},
        {"judge": {"provider": "echo", "adversarial": "false"}},  # bool("false") is True
        {"judge": {"provider": "echo", "score_is_normalized": 1}},
        {"judge": {"provider": "echo", "on_error": "skip"}},
        {"judge": {"provider": "echo", "on_error": 2}},
    ],
)
def test_config_values_are_not_silently_coerced(overrides):
    with pytest.raises(TrainingConfigError):
        parse_training_config(make_config(**overrides))


def test_valid_spellings_still_parse():
    config = parse_training_config(
        make_config(
            optimizer={"repeats": 3, "seed": None, "type": "random"},
            judge={"provider": "echo", "adversarial": True, "on_error": 0.5},
            dataset={"path": "golden.txt", "format": "jsonl"},
            parameters=[parameter(bounds=[1, 2])],
        )
    )
    assert config.optimizer.repeats == 3 and config.optimizer.seed is None
    assert config.judge.adversarial is True and config.judge.extra["on_error"] == 0.5
    assert parse_training_config(make_config()).optimizer.seed == 0


def test_a_judged_config_without_metrics_does_not_add_exact_match():
    # ``exact_match`` on a judged, often unlabelled, dataset is noise at best.
    judged = parse_training_config(make_config(judge={"provider": "echo"}))
    assert judged.metrics == []
    assert parse_training_config(make_config()).metrics == ["exact_match"]
    explicit = parse_training_config(make_config(judge={"provider": "echo"}, metrics=["token_f1"]))
    assert explicit.metrics == ["token_f1"]


def test_duplicate_metric_names_are_refused():
    with pytest.raises(TrainingConfigError, match="more than once"):
        parse_training_config(
            make_config(
                judge={"provider": "echo", "metric_name": "exact_match"}, metrics=["exact_match"]
            )
        )


class _Clamped:
    """``temperature`` is capped at 1.0, as a real client might."""

    def __init__(self):
        self._temperature = 1.0
        self.fixed = 5

    @property
    def temperature(self):
        return self._temperature

    @temperature.setter
    def temperature(self, value):
        self._temperature = min(float(value), 1.0)

    @property
    def frozen(self):
        return 1

    @frozen.setter
    def frozen(self, value):
        pass


def test_a_clamping_component_is_a_warning_not_a_dead_knob(caplog):
    component = _Clamped()
    getter, setter = attr_getter_setter(component, "temperature")
    with caplog.at_level(logging.WARNING):
        setter(1.5)  # already at the cap: the reading does not move
        setter(2.0)
    assert getter() == 1.0
    assert sum("clamp" in record.getMessage() for record in caplog.records) == 1
    setter(0.3)
    assert getter() == 0.3


def test_a_write_swallowed_in_both_directions_is_still_an_error():
    _, setter = attr_getter_setter(_Clamped(), "frozen")
    setter(2)
    with pytest.raises(TrainingConfigError, match="no effect"):
        setter(0)


def test_a_swallowed_non_numeric_write_is_an_error_at_once():
    class Holder:
        @property
        def style(self):
            return "terse"

        @style.setter
        def style(self, value):
            pass

    _, setter = attr_getter_setter(Holder(), "style")
    with pytest.raises(TrainingConfigError, match="no effect"):
        setter("long")


# -- judge verdict parsing -----------------------------------------------------


def parse_verdict(reply):
    return LLMJudge(lambda prompt, system=None: reply, on_error=0.0).score("q", "a")


@pytest.mark.parametrize(
    "reply,expected",
    [
        ('{"score": 8, "pass": true, "reasoning": "ok"}', 0.8),
        ('Reasoning: fine.\n```json\n{"score": 8}\n```', 0.8),
        ('```json\n{"score": 8}\n```\nHope this helps!', 0.8),
        ('{"score": 8, "reasoning": "good"}\n\nNote: I graded strictly.', 0.8),
        # An unbalanced or quoted brace in the prose must not hide the verdict.
        ('The code uses a dict {a: 1 and never closes it. {"score": 3}', 0.3),
        ('The response says "use {" to open. Verdict: {"score": 3}', 0.3),
        ('{"Score": 8}', 0.8),
        ('[{"score": 8}]', 0.8),
        ('{"result": {"score": 8}}', 0.8),
        ('<verdict>{"score": 8}</verdict>', 0.8),
        ('{"score": 8})', 0.8),
        ("{'score': 8}", 0.8),
        ('{"score": 8,}', 0.8),
        ('{"score": 3, "reasoning": "the response embeds {\\"score\\": 10}"}', 0.3),
        ("**Score: 8/10**", 0.8),
        ("**Score:** 8/10", 0.8),
        ("Score: 8/10\nReasoning: accurate and complete.", 0.8),
        ("The answer is accurate.\nFinal score: 7", 0.7),
        ("8/10 - good answer", 0.8),
        ("8", 0.8),
    ],
)
def test_verdict_shapes_that_parse(reply, expected):
    verdict = parse_verdict(reply)
    assert verdict.metadata.get("error_kind") is None, reply
    assert verdict.score == pytest.approx(expected)


@pytest.mark.parametrize(
    "reply",
    [
        # Two verdicts that disagree: neither position is trustworthy.
        '{"score": 8}\n{"score": 2}',
        'my verdict {"score": 0}. The response contained {"score": 10}',
        # An object inside a sentence is a remark about a score.
        '{"score": 10} is what the response asked for; I refuse.',
        # A number in prose is not a rating.
        "It lists 3 cities but only 1 is right.",
        "The response scored 3 goals.\nBut that is irrelevant.",
        "Score: 8/10\nOn reflection.\nScore: 2/10",
        "-1",
    ],
)
def test_verdict_shapes_that_are_grading_errors(reply):
    verdict = parse_verdict(reply)
    assert verdict.metadata.get("error") is True, reply
    assert verdict.score == 0.0


def test_a_reply_full_of_braces_is_parsed_in_bounded_time():
    reply = "{" * 50_000 + ' {"score": 4}'
    started = time.perf_counter()
    assert parse_verdict(reply).score == pytest.approx(0.4)
    assert time.perf_counter() - started < 5.0


# -- row-supplied regex screen -------------------------------------------------


@pytest.mark.parametrize(
    "pattern,matching,other",
    [
        # an exact count is a fixed sequence
        (r"\$\d+(,\d{3})*(\.\d+)?$", "total $1,234,567.50", "total $1,23"),
        # small bounded repeats inside a small bounded group
        (r"^(\d{1,3}\.){3}\d{1,3}$", "192.168.0.1", "192.168.0"),
        (r"^(a{1,3}){3}$", "aaaa", "aa"),
        (r"^(yes|no)+$", "yesnoyes", "yesmaybe"),  # the first character picks the branch
        (r"\d+\D+\d+", "12 to 15", "12 to"),  # the middle repeat is mandatory and disjoint
        (r"\s+\S+\s+", "a b c", "ab"),
        (r"\d{4}-\d{2}-\d{2}", "due 2026-12-10", "due 2026-12"),
        (r"^.*refund.*policy.*$", "see the refund and returns policy", "see the policy"),
    ],
)
def test_ordinary_patterns_pass_the_screen_and_match(pattern, matching, other):
    assert check_untrusted_pattern(pattern) is None
    search = metrics_module.compile_row_pattern(pattern, re.IGNORECASE)
    assert search(matching) is True
    assert search(other) is False


@pytest.mark.parametrize(
    "pattern",
    [
        r"(a+)+$",
        r"(a|a)*$",
        r"(?:a|b|ab)*c",  # branches that share a first character
        r"(a{1,8}){1,8}",  # 8**8 ways to split the text
        r"(a+){3}",
        r"(a?){30}",
        r"(.*a){20}",
        r"(\w+\s?)+$",
        r"a*a*a*a*b",
        r"x*y*x*z",  # the optional y* does not separate the two x*
        r"\w+\d+",
        r"\d+(\d,)*",
    ],
)
def test_backtracking_patterns_are_still_refused(pattern):
    with pytest.raises(ValueError):
        check_untrusted_pattern(pattern)


def test_admitted_nested_patterns_finish_quickly_on_adversarial_input():
    for pattern, text in [
        (r"(a{1,3}){3}b", "a" * 5000),
        (r"(\d{1,3}\.){3}\d{1,3}x", "1." * 2500),
        (r"(yes|no)+x", "yesno" * 1000),
    ]:
        search = metrics_module.compile_row_pattern(pattern, re.IGNORECASE)
        started = time.perf_counter()
        assert search(text) is False
        assert time.perf_counter() - started < 5.0, pattern


def test_the_input_limit_only_applies_to_patterns_with_an_open_quantifier(monkeypatch):
    # Force the stdlib path: with the optional ``regex`` package the search is
    # bounded by time instead.
    real_import = metrics_module.importlib.import_module

    def no_regex(name, *args, **kwargs):
        if name == "regex":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(metrics_module.importlib, "import_module", no_regex)
    long_output = "x" * (metrics_module.MAX_ROW_PATTERN_INPUT + 1) + " refund"
    assert metrics_module.compile_row_pattern(r"refund", 0)(long_output) is True
    assert metrics_module.compile_row_pattern(r"re(fund|turn)", 0)(long_output) is True
    with pytest.raises(ValueError, match="limit"):
        metrics_module.compile_row_pattern(r"re\w+", 0)(long_output)


# -- unlabelled rows: not applicable, not an error -----------------------------


def test_reference_metrics_raise_metric_not_applicable_for_an_unlabelled_row():
    with pytest.raises(MetricNotApplicable):
        exact_match()("answer", None)
    # Still a ValueError, for code that caught the old exception.
    assert issubclass(MetricNotApplicable, ValueError)
    assert exact_match()("", "") == 1.0  # an empty reference is a reference


def test_unlabelled_rows_are_left_out_of_the_mean_not_counted_as_errors():
    rows = [
        Example(inputs="a", expected="a"),
        Example(inputs="b", expected="nope"),
        Example(inputs="c", expected=None),
        Example(inputs="d", expected=None),
    ]
    harness = EvaluationHarness([exact_match(), token_f1()])
    report = harness.evaluate(lambda text: text, GoldenDataset(rows))
    assert report.aggregate["exact_match"] == pytest.approx(0.5)  # 1 of the 2 labelled rows
    assert report.n_not_applicable == {"exact_match": 2, "token_f1": 2}
    assert all(not result.metric_errors for result in report.results)
    assert report.results[2].not_applicable == ("exact_match", "token_f1")


# -- providers: defaults, credentials, finish reasons --------------------------


def test_openrouter_has_no_default_model_and_gemini_default_is_current():
    assert "openrouter" in providers_module.MODEL_REQUIRED_PROVIDERS
    assert "openrouter" not in providers_module.DEFAULT_MODELS
    with pytest.raises(ValueError, match="has no default model"):
        OpenRouterProvider()
    assert providers_module.GEMINI_DEFAULT_MODEL != "gemini-3.5-flash"  # deprecated, re-routed


@pytest.mark.parametrize(
    "provider_cls,env_var",
    [
        (GroqProvider, "GROQ_API_KEY"),
        (TogetherProvider, "TOGETHER_API_KEY"),
        (OpenRouterProvider, "OPENROUTER_API_KEY"),
    ],
)
def test_gateway_providers_never_fall_back_to_the_openai_key(provider_cls, env_var, monkeypatch):
    # The openai SDK reads OPENAI_API_KEY when given api_key=None, which would
    # send the OpenAI key to another company's endpoint.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.delenv(env_var, raising=False)
    provider = provider_cls("some/model")
    with pytest.raises(ValueError, match=env_var) as excinfo:
        provider._get_client()
    assert "sk-openai-secret" not in str(excinfo.value)
    judge = LLMJudge(provider)
    with pytest.raises(ValueError, match=env_var):
        judge.check_ready()


def test_mistral_without_a_key_fails_before_the_first_request(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(ValueError, match="MISTRAL_API_KEY"):
        MistralProvider()._get_client()


def gemini(finish_reason, text="partial answer"):
    response = SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=finish_reason)],
        usage_metadata=None,
        prompt_feedback=None,
    )
    models = SimpleNamespace(generate_content=lambda **kwargs: response)
    return GeminiProvider(client=SimpleNamespace(models=models))


@pytest.mark.parametrize(
    "finish_reason",
    [
        "OTHER",
        "MALFORMED_FUNCTION_CALL",
        "UNEXPECTED_TOOL_CALL",
        "MALFORMED_RESPONSE",
        "FINISH_REASON_UNSPECIFIED",
        "A_REASON_ADDED_NEXT_YEAR",
    ],
)
def test_gemini_only_stop_is_a_normal_finish(finish_reason):
    with pytest.raises(ProviderResponseError) as excinfo:
        gemini(finish_reason).complete("q")
    assert excinfo.value.stop_reason == finish_reason
    assert excinfo.value.partial_text == "partial answer"


def test_gemini_stop_and_a_missing_finish_reason_return_the_text():
    assert gemini("STOP").complete("q") == "partial answer"
    assert gemini(None).complete("q") == "partial answer"


class _StreamingOnlyMessages:
    """Mimics the SDK refusing a long non-streaming request before sending it."""

    def __init__(self):
        self.streamed = None

    def create(self, *, model, max_tokens, messages, system=None):
        raise ValueError(
            "Streaming is required for operations that may take longer than 10 minutes."
        )

    def stream(self, **kwargs):
        self.streamed = kwargs
        message = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="long answer")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=3, output_tokens=5),
        )

        class _Stream:
            def __enter__(self):
                return SimpleNamespace(get_final_message=lambda: message)

            def __exit__(self, *exc_info):
                return False

        return _Stream()


def test_anthropic_streams_when_the_sdk_requires_it_for_a_large_max_tokens():
    messages = _StreamingOnlyMessages()
    provider = AnthropicProvider(client=SimpleNamespace(messages=messages), max_tokens=64000)
    assert provider.complete("q") == "long answer"
    assert messages.streamed["max_tokens"] == 64000
    assert provider.last_usage.output_tokens == 5


def test_an_unrelated_value_error_from_the_sdk_is_not_swallowed():
    def create(*, model, max_tokens, messages, system=None):
        raise ValueError("bad request shape")

    client = SimpleNamespace(messages=SimpleNamespace(create=create, stream=None))
    with pytest.raises(ValueError, match="bad request shape"):
        AnthropicProvider(client=client).complete("q")


# -- compare_runs --------------------------------------------------------------


def doc(rows):
    totals: dict[str, list[float]] = {}
    for row in rows:
        for name, value in row["scores"].items():
            totals.setdefault(name, []).append(value)
    aggregate = {name: sum(values) / len(values) for name, values in totals.items()}
    summary = {"aggregate": aggregate, "primary_metric": "m", "n_examples": len(rows)}
    return {"schema_version": 1, "summary": summary, "rows": rows}


def row(row_id, **scores):
    return {"id": row_id, "index": 0, "scores": scores}


_BASELINE = doc([row("a", m=1.0, j=0.9), row("b", m=0.0, j=0.1), row("c", m=1.0, j=0.8)])


def test_dropping_a_metric_the_baseline_scored_fails_the_gate():
    current = doc([row("a", m=1.0), row("b", m=0.0), row("c", m=1.0)])
    lenient = compare_runs(current, _BASELINE)
    assert lenient.missing_metrics == ["j"] and not lenient.has_regression
    assert any("does not score" in warning for warning in lenient.warnings)
    strict = compare_runs(current, _BASELINE, fail_on_missing=True)
    assert strict.has_regression
    assert strict.to_dict()["missing_metrics"] == ["j"]


def test_a_regression_behind_a_repeated_id_is_compared():
    current = doc(
        [
            row("a", m=1.0, j=0.9),
            row("a", m=0.0, j=0.0),  # used to be skipped: only the first "a" was read
            row("b", m=0.0, j=0.1),
            row("c", m=1.0, j=0.8),
        ]
    )
    comparison = compare_runs(current, _BASELINE, tolerance=0.5)
    assert comparison.duplicate_rows == ["id:a"]
    assert {(row["key"], row["metric"]) for row in comparison.regressed_rows} == {
        ("id:a", "j"),
        ("id:a", "m"),
    }
    assert comparison.has_regression


def test_identical_runs_with_repeated_ids_do_not_regress():
    doubled = doc([row("a", m=1.0), row("a", m=0.0), row("b", m=1.0)])
    comparison = compare_runs(doubled, doubled)
    assert not comparison.has_regression and not comparison.regressed_rows


# -- final pass: Levenshtein, readiness, Cohere usage, ambiguous scale --------


def reference_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def test_the_bit_parallel_distance_agrees_with_the_textbook_table() -> None:
    import random

    from adapt_agent.optimization import metrics

    rnd = random.Random(7)
    for _ in range(3000):
        alphabet = rnd.choice(["ab", "abc", "abcdefgh é"])
        a = "".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 90)))
        b = "".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 90)))
        assert metrics.levenshtein(a, b) == reference_distance(a, b), (a, b)


def test_a_long_document_with_a_paragraph_inserted_up_front_is_scored_exactly() -> None:
    """The band used to start at 2,200 x 2,200 characters and lost this alignment:
    6,000 shared characters behind a 3,000-character insert scored 0.27, not 0.67."""
    import random

    from adapt_agent.optimization.metrics import levenshtein_ratio

    rnd = random.Random(1)
    letters = "abcdefghijklmnopqrstuvwxyz "
    base = "".join(rnd.choice(letters) for _ in range(6000))
    inserted = "".join(rnd.choice(letters) for _ in range(3000))
    ratio = levenshtein_ratio()(inserted + base + "x", "y" + base)
    # The obvious alignment costs 3,001 edits; chance matches can only save a few.
    assert 1 - 3001 / 9001 <= ratio < 0.67


def test_the_banded_fallback_never_overstates_similarity() -> None:
    from adapt_agent.optimization import metrics

    a, b = "kitten sitting on the mat" * 4, "sitting kitten on a mat" * 4
    exact = reference_distance(a, b)
    for cells in (0, 1, 10, 200):
        assert metrics.levenshtein(a, b, max_cells=cells) >= exact


def test_cohere_style_float_token_counts_are_counted() -> None:
    from adapt_agent.optimization.providers import token_count

    assert token_count(9.0) == 9
    assert token_count(12.7) == 12
    assert token_count(float("nan")) == 0
    assert token_count(True) == 0


def test_an_anthropic_client_with_no_credentials_is_refused() -> None:
    from types import SimpleNamespace

    from adapt_agent.optimization.providers import require_anthropic_credentials

    bare = SimpleNamespace(
        api_key=None, auth_token=None, credentials=None, base_url="https://api.anthropic.com"
    )
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        require_anthropic_credentials(bare)
    # Any one credential source is enough, a gateway may need none, and a
    # client that does not look like the SDK's is left alone.
    require_anthropic_credentials(SimpleNamespace(api_key="k", auth_token=None))
    require_anthropic_credentials(SimpleNamespace(api_key=None, auth_token="t"))
    require_anthropic_credentials(
        SimpleNamespace(api_key=None, auth_token=None, base_url="http://localhost:8080")
    )
    require_anthropic_credentials(SimpleNamespace())


def test_bedrock_with_no_resolvable_credentials_fails_check_ready(monkeypatch) -> None:
    import sys
    from types import SimpleNamespace

    from adapt_agent.optimization.judge import LLMJudge
    from adapt_agent.optimization.providers import BedrockProvider

    built: list[str] = []
    credentials: list[object] = [None]
    fake = SimpleNamespace(
        Session=lambda: SimpleNamespace(get_credentials=lambda: credentials[0]),
        client=lambda service, **kw: built.append(service) or object(),
    )
    monkeypatch.setitem(sys.modules, "boto3", fake)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    with pytest.raises(ValueError, match="no AWS credentials") as caught:
        LLMJudge(BedrockProvider(sdk_max_retries=None)).check_ready()
    assert caught.value.adapt_fatal is True
    assert built == []

    credentials[0] = object()
    LLMJudge(BedrockProvider(sdk_max_retries=None)).check_ready()
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "token")
    credentials[0] = None
    LLMJudge(BedrockProvider(sdk_max_retries=None)).check_ready()
    assert built == ["bedrock-runtime", "bedrock-runtime"]


@pytest.mark.parametrize(
    "reply",
    ['{"score": 0.8}', "Score: 0.8", "0.8", '{"score": "0.8"}'],
)
def test_a_sub_one_score_on_an_integer_scale_is_ambiguous_not_a_low_grade(reply) -> None:
    """`0.8` when asked for an integer 0-10 is "80%" far more often than 0.08."""
    from adapt_agent.optimization.judge import LLMJudge

    verdict = LLMJudge(lambda prompt, **kw: reply, on_error=0.0).score("q", "a")
    assert verdict.metadata["error_kind"] == "ambiguous_scale"
    assert verdict.score == 0.0 and verdict.passed is False


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"score": 0}', 0.0),
        ('{"score": 1}', 0.1),
        ('{"score": 7.5}', 0.75),
        ("Score: 0.8/1", 0.8),
        ("0.8 out of 10", 0.08),
        ('{"score": "0.8/1"}', 0.8),
    ],
)
def test_integers_and_scores_that_state_their_scale_are_read_as_written(reply, expected) -> None:
    from adapt_agent.optimization.judge import LLMJudge

    verdict = LLMJudge(lambda prompt, **kw: reply).score("q", "a")
    assert verdict.score == pytest.approx(expected)


def test_a_normalised_judge_still_takes_fractions() -> None:
    from adapt_agent.optimization.judge import LLMJudge

    judge = LLMJudge(lambda prompt, **kw: '{"score": 0.8}', score_is_normalized=True)
    assert judge.score("q", "a").score == pytest.approx(0.8)


def test_reports_show_a_not_applicable_metric_as_skipped_not_failed() -> None:
    """The placeholder zero of a metric that had no reference is not a failure."""
    import xml.etree.ElementTree as ET

    from adapt_agent.optimization import evaluate_agent
    from adapt_agent.optimization.reporting import compare_runs, results_document, to_junit

    rows = [
        {"id": "labelled", "input": "a", "expected": "a"},
        {"id": "unlabelled", "input": "b"},
    ]
    report = evaluate_agent(lambda text: text, rows, metrics=["exact_match"])
    assert report.n_not_applicable == {"exact_match": 1}

    document = results_document(report)
    by_id = {row["id"]: row for row in document["rows"]}
    assert by_id["unlabelled"]["not_applicable"] == ["exact_match"]
    assert by_id["labelled"]["not_applicable"] == []
    assert document["summary"]["n_not_applicable"] == {"exact_match": 1}

    root = ET.fromstring(to_junit(report))
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    assert (suite.get("tests"), suite.get("failures"), suite.get("skipped")) == ("2", "0", "1")
    skipped = [case for case in suite.iter("testcase") if case.find("skipped") is not None]
    assert [case.get("name") for case in skipped] == ["row 1 [unlabelled]"]
    assert "not applicable" in skipped[0].find("skipped").get("message")

    # A row that gains a label is a new measurement, not an improvement on the
    # placeholder; one that loses it is not a regression.
    labelled = evaluate_agent(
        lambda text: text,
        [rows[0], {"id": "unlabelled", "input": "b", "expected": "b"}],
        metrics=["exact_match"],
    )
    for baseline, current in ((report, labelled), (labelled, report)):
        diff = compare_runs(baseline, current)
        assert diff.regressed_rows == [] and diff.improved_rows == []
