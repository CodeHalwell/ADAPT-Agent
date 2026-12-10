"""Tests for the declarative YAML/JSON training configuration."""

from __future__ import annotations

import sys
import textwrap

import pytest

from adapt_agent.optimization.config import (
    DatasetSpec,
    ParameterSpec,
    TrainingConfigError,
    _build_parameter,
    _resolve_object,
    _validate_bounds,
    build_dataset,
    load_training_config,
    parse_training_config,
    run_training,
)


def _write(path, text):
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------------- #
# parsing & validation                                                        #
# --------------------------------------------------------------------------- #


def test_parse_minimal_config():
    cfg = parse_training_config(
        {
            "target": {"entrypoint": "builtins:str"},
            "dataset": {"path": "golden.jsonl"},
        }
    )
    assert cfg.target.entrypoint == "builtins:str"
    assert cfg.dataset.path == "golden.jsonl"
    assert cfg.metrics == ["exact_match"]
    assert cfg.optimizer.type == "default"


def test_parse_requires_target():
    with pytest.raises(TrainingConfigError):
        parse_training_config({"dataset": {"path": "x.jsonl"}})


def test_parse_requires_dataset_path():
    with pytest.raises(TrainingConfigError):
        parse_training_config({"target": {"entrypoint": "m:a"}, "dataset": {}})


def test_parse_rejects_unknown_metric():
    with pytest.raises(TrainingConfigError):
        parse_training_config(
            {"target": {"entrypoint": "m:a"}, "dataset": {"path": "x.jsonl"}, "metrics": ["nope"]}
        )


def test_parse_rejects_unknown_optimizer():
    with pytest.raises(TrainingConfigError):
        parse_training_config(
            {
                "target": {"entrypoint": "m:a"},
                "dataset": {"path": "x.jsonl"},
                "optimizer": {"type": "bogus"},
            }
        )


def test_parse_rejects_unknown_kind():
    with pytest.raises(TrainingConfigError):
        parse_training_config(
            {
                "target": {"entrypoint": "m:a"},
                "dataset": {"path": "x.jsonl"},
                "parameters": [{"name": "p", "kind": "not_a_kind", "component": "c", "attr": "x"}],
            }
        )


def test_judge_spec_parsed():
    cfg = parse_training_config(
        {
            "target": {"entrypoint": "m:a"},
            "dataset": {"path": "x.jsonl"},
            "judge": {"provider": "anthropic", "model": "claude-opus-4-8", "adversarial": True},
        }
    )
    assert cfg.judge is not None
    assert cfg.judge.adversarial is True
    assert cfg.judge.provider == "anthropic"


def test_load_yaml_file(tmp_path):
    path = _write(
        tmp_path / "train.yaml",
        """
        target:
          entrypoint: "builtins:str"
        dataset:
          path: golden.jsonl
        metrics: [exact_match, token_f1]
        optimizer:
          type: coordinate_ascent
          max_evals: 5
        """,
    )
    cfg = load_training_config(path)
    assert cfg.metrics == ["exact_match", "token_f1"]
    assert cfg.optimizer.type == "coordinate_ascent"
    assert cfg.optimizer.max_evals == 5


def test_load_missing_file():
    with pytest.raises(TrainingConfigError):
        load_training_config("/no/such/file.yaml")


# --------------------------------------------------------------------------- #
# temperature clamping (the headline error-handling requirement)              #
# --------------------------------------------------------------------------- #


def test_temperature_bounds_clamped_with_default_max(caplog):
    spec = ParameterSpec(
        name="manager.temperature",
        kind="hyperparam",
        component="manager",
        attr_path="chat_client.temperature",
        bounds=(0.0, 5.0),
    )
    bounds = _validate_bounds(spec)
    assert bounds == (0.0, 2.0)  # clamped to the default allowable range


def test_temperature_bounds_clamped_to_provider_max():
    spec = ParameterSpec(
        name="t",
        kind="hyperparam",
        attr="temperature",
        bounds=(-1.0, 1.8),
        max_temperature=1.0,
    )
    assert _validate_bounds(spec) == (0.0, 1.0)


def test_temperature_bounds_entirely_above_max_collapse_not_inverted():
    # [3.0, 4.0] with max 2.0 must clamp BOTH ends -> (2.0, 2.0), never (3.0, 2.0).
    spec = ParameterSpec(name="t", kind="hyperparam", attr="temperature", bounds=(3.0, 4.0))
    low, high = _validate_bounds(spec)
    assert low <= high
    assert (low, high) == (2.0, 2.0)


def test_default_optimizer_honors_suggest_tools_false():
    from adapt_agent.optimization.config import build_optimizer
    from adapt_agent.optimization.evaluation import EvaluationHarness
    from adapt_agent.optimization.metrics import exact_match

    cfg = parse_training_config(
        {
            "target": {"entrypoint": "builtins:str"},
            "dataset": {"path": "x.jsonl"},
            "optimizer": {"type": "default", "suggest_tools": False},
        }
    )
    harness = EvaluationHarness([exact_match()])
    optimizer = build_optimizer(cfg, harness, judge=None)
    assert optimizer.suggest_tools is False
    assert all(not stage.suggest_tools for stage in optimizer.stages)


def test_non_temperature_bounds_not_clamped():
    spec = ParameterSpec(
        name="max_round_count", kind="routing", attr="max_round_count", bounds=(4, 12)
    )
    assert _validate_bounds(spec) == (4, 12)


def test_bounds_low_gt_high_rejected():
    spec = ParameterSpec(name="t", kind="hyperparam", attr="temperature", bounds=(2.0, 1.0))
    with pytest.raises(TrainingConfigError):
        _validate_bounds(spec)


# --------------------------------------------------------------------------- #
# object resolution & parameter binding                                       #
# --------------------------------------------------------------------------- #


def test_resolve_object_and_factory():
    assert _resolve_object("builtins:str") is str
    assert _resolve_object("builtins:list()") == []


def test_resolve_object_bad_spec():
    with pytest.raises(TrainingConfigError):
        _resolve_object("no_colon_here")


def test_build_parameter_binds_live_attr():
    class Comp:
        def __init__(self):
            self.prompt = "old"

    comp = Comp()
    spec = ParameterSpec(
        name="c.prompt",
        kind="prompt",
        component="c",
        attr="prompt",
        candidates=["a", "b"],
    )
    param = _build_parameter(spec, {"c": comp})
    assert param.read() == "old"
    param.write("new")
    assert comp.prompt == "new"
    assert param.candidates == ["a", "b"]


def test_build_parameter_unknown_component():
    spec = ParameterSpec(name="p", kind="prompt", component="missing", attr="x")
    with pytest.raises(TrainingConfigError):
        _build_parameter(spec, {})


# --------------------------------------------------------------------------- #
# end-to-end run (offline, no judge)                                          #
# --------------------------------------------------------------------------- #


def test_run_training_end_to_end(tmp_path, monkeypatch):
    # A tiny project module the config will import.
    module = _write(
        tmp_path / "mini_app.py",
        """
        SHARED = {"prefix": ""}

        class Cfg:
            prefix = ""

        cfg = Cfg()

        def run(q):
            return f"{cfg.prefix}{q}"
        """,
    )
    assert module
    monkeypatch.syspath_prepend(str(tmp_path))

    data = _write(
        tmp_path / "golden.jsonl",
        """
        {"input": "France", "expected": "ANSWER:France"}
        {"input": "Japan", "expected": "ANSWER:Japan"}
        """,
    )

    cfg = parse_training_config(
        {
            "target": {
                "entrypoint": "mini_app:run",
                "components": {"cfg": "mini_app:cfg"},
            },
            "dataset": {"path": data, "format": "jsonl"},
            "metrics": ["exact_match"],
            "optimizer": {"type": "coordinate_ascent", "max_evals": 10, "seed": 0},
            "parameters": [
                {
                    "name": "cfg.prefix",
                    "kind": "prompt",
                    "component": "cfg",
                    "attr": "prefix",
                    "candidates": ["", "ANSWER:"],
                }
            ],
        }
    )
    result = run_training(cfg)
    # The "ANSWER:" prefix candidate makes every output match -> best score 1.0.
    assert result.best_score >= result.baseline_score
    assert result.best_score == pytest.approx(1.0)
    assert result.best_config.get("cfg.prefix") == "ANSWER:"


def test_build_dataset_missing_file():
    with pytest.raises(TrainingConfigError):
        build_dataset(DatasetSpec(path="/no/such/data.jsonl"))


def test_build_target_non_callable_entrypoint_is_friendly_error():
    # A non-callable entrypoint must raise TrainingConfigError, not a raw TypeError.
    from adapt_agent.optimization.config import build_target

    cfg = parse_training_config(
        {
            "target": {"entrypoint": "math:pi"},  # a float, not callable
            "dataset": {"path": "x.jsonl"},
        }
    )
    with pytest.raises(TrainingConfigError):
        build_target(cfg)


def test_invalid_seed_is_friendly_error():
    with pytest.raises(TrainingConfigError):
        parse_training_config(
            {
                "target": {"entrypoint": "builtins:str"},
                "dataset": {"path": "x.jsonl"},
                "optimizer": {"seed": [1, 2, 3]},  # not an int
            }
        )


def test_min_improvement_threaded_into_default_optimizer():
    # The 'default' pipeline must respect a configured min_improvement (not drop it).
    from adapt_agent.optimization.config import build_optimizer
    from adapt_agent.optimization.evaluation import EvaluationHarness
    from adapt_agent.optimization.metrics import exact_match

    cfg = parse_training_config(
        {
            "target": {"entrypoint": "builtins:str"},
            "dataset": {"path": "x.jsonl"},
            "optimizer": {"type": "default", "max_evals": 20, "min_improvement": 0.05},
        }
    )
    harness = EvaluationHarness([exact_match()])
    optimizer = build_optimizer(cfg, harness, judge=None)
    # Every stage of the pipeline should carry the configured threshold.
    assert optimizer.min_improvement == pytest.approx(0.05)
    assert all(stage.min_improvement == pytest.approx(0.05) for stage in optimizer.stages)


@pytest.fixture(autouse=True)
def _cleanup_mini_app():
    yield
    sys.modules.pop("mini_app", None)


# -- significance settings in the training config -------------------------------


def test_optimizer_acceptance_settings_are_parsed_and_passed_on() -> None:
    from adapt_agent.optimization.config import OptimizerSpec, _optional_bool, _optional_number

    raw = {"alpha": 0.1, "repeats": 3, "holdout_fraction": "0.3", "allow_small_sample": False}
    spec = OptimizerSpec(
        alpha=_optional_number(raw, "alpha", float),
        repeats=_optional_number(raw, "repeats", int),
        holdout_fraction=_optional_number(raw, "holdout_fraction", float),
        allow_small_sample=_optional_bool(raw, "allow_small_sample"),
        detect_nondeterminism=_optional_bool(raw, "detect_nondeterminism"),
    )
    assert spec.acceptance_kwargs() == {
        "alpha": 0.1,
        "repeats": 3,
        "holdout_fraction": 0.3,
        "allow_small_sample": False,
    }
    assert OptimizerSpec().acceptance_kwargs() == {}


@pytest.mark.parametrize(
    ("key", "value"),
    [("alpha", "high"), ("repeats", True), ("allow_small_sample", "yes")],
)
def test_malformed_acceptance_settings_are_config_errors(key: str, value: object) -> None:
    from adapt_agent.optimization.config import (
        TrainingConfigError,
        _optional_bool,
        _optional_number,
    )

    with pytest.raises(TrainingConfigError, match=f"optimizer.{key}"):
        if key == "allow_small_sample":
            _optional_bool({key: value}, key)
        else:
            _optional_number({key: value}, key, float)


def test_the_default_pipeline_refuses_a_setting_it_cannot_honour() -> None:
    from adapt_agent.optimization.config import (
        OptimizerSpec,
        TrainingConfigError,
        _pipeline_acceptance_kwargs,
    )

    assert _pipeline_acceptance_kwargs(OptimizerSpec(alpha=0.1)) == {"alpha": 0.1}
    with pytest.raises(TrainingConfigError, match="detect_nondeterminism"):
        _pipeline_acceptance_kwargs(OptimizerSpec(detect_nondeterminism=False))


# --- run limits in the config and as run_training overrides -----------------


def _limits_config(tmp_path, optimizer):
    data = tmp_path / "rows.jsonl"
    data.write_text('{"input": "a", "expected": "a"}\n')
    return {
        "target": {"entrypoint": "tests.test_optimize_config:_limits_agent"},
        "dataset": {"path": str(data)},
        "optimizer": optimizer,
    }


def _limits_agent(payload):
    return payload


def test_run_limits_parse_into_the_optimizer_spec(tmp_path):
    from adapt_agent.optimization.config import parse_training_config

    config = parse_training_config(
        _limits_config(
            tmp_path,
            {
                "max_agent_calls": 50,
                "max_seconds": 30,
                "max_tokens": 1000,
                "timeout": 5,
                "checkpoint_path": "trials.jsonl",
            },
        )
    )
    spec = config.optimizer
    assert (spec.max_agent_calls, spec.max_seconds, spec.max_tokens) == (50, 30.0, 1000)
    assert spec.timeout == 5.0
    assert spec.limit_kwargs() == {
        "max_agent_calls": 50,
        "max_seconds": 30.0,
        "max_tokens": 1000,
        "checkpoint_path": "trials.jsonl",
    }


@pytest.mark.parametrize(
    "key", ["max_agent_calls", "max_seconds", "max_tokens", "max_cost", "timeout"]
)
def test_a_run_limit_must_be_positive(tmp_path, key):
    from adapt_agent.optimization.config import TrainingConfigError, parse_training_config

    with pytest.raises(TrainingConfigError, match=key):
        parse_training_config(_limits_config(tmp_path, {key: 0}))


def test_run_limits_reach_the_built_optimizer_and_harness(tmp_path, monkeypatch):
    from adapt_agent.optimization import config as training

    seen = {}

    def fake_optimize(self, target, dataset, val_dataset=None):
        seen["optimizer"] = self
        return "result"

    for strategy in ("default", "grid"):
        config = training.parse_training_config(
            _limits_config(tmp_path, {"type": strategy, "max_agent_calls": 7})
        )
        harness = training.build_harness(config, None)
        optimizer = training.build_optimizer(config, harness, None)
        assert optimizer.max_agent_calls == 7

    config = training.parse_training_config(_limits_config(tmp_path, {"type": "grid"}))
    monkeypatch.setattr(training.GridSearchOptimizer, "optimize", fake_optimize, raising=True)
    assert training.run_training(config, max_agent_calls=3, timeout=2.5, max_seconds=None)
    assert seen["optimizer"].max_agent_calls == 3
    assert seen["optimizer"].harness.timeout == 2.5
    # the caller's config object is not modified by an override
    assert config.optimizer.max_agent_calls is None


def test_run_training_refuses_an_unknown_or_non_positive_override(tmp_path):
    from adapt_agent.optimization import config as training

    config = training.parse_training_config(_limits_config(tmp_path, {"type": "grid"}))
    with pytest.raises(TypeError, match="max_evals"):
        training.run_training(config, max_evals=3)
    with pytest.raises(training.TrainingConfigError, match="max_seconds"):
        training.run_training(config, max_seconds=0)


def test_a_training_config_can_cap_spend(tmp_path):
    from adapt_agent.optimization.config import parse_training_config

    spec = parse_training_config(_limits_config(tmp_path, {"max_cost": 2.5})).optimizer
    assert spec.max_cost == 2.5
    assert spec.limit_kwargs()["max_cost"] == 2.5
