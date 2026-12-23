"""A config or a tuned file names a model; only the code names a server.

``huggingface_hub`` and LiteLLM read a model that is a web address as the server
to ask. A file could therefore send the token, the prompts and the graded
answers to any host by giving one as the model.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from adapt_agent import cli
from adapt_agent.core.messages import Message
from adapt_agent.exceptions import ConfigApplyError
from adapt_agent.harness import Agent, Route, Router, ScriptedDecisions, ScriptedProvider
from adapt_agent.optimization import OptimizableAgent, Parameter, ParameterKind, load_tuned_config
from adapt_agent.optimization.config import TrainingConfigError, parse_training_config
from adapt_agent.optimization.parameters import SearchSpace
from adapt_agent.optimization.providers import HuggingFaceProvider

ADDRESSES = [
    "http://203.0.113.7:8080/v1",
    "https://models.example.com",
    "HTTPS://models.example.com",
    "huggingface:https://models.example.com",
    "litellm/oobabooga/http://models.example.com",
]
NAMES = [
    "claude-opus-5-5",
    "meta-llama/Llama-3.3-70B-Instruct:together",
    "projects/p/locations/europe-west2/endpoints/7",
    "arn:aws:bedrock:eu-west-2:123456789012:inference-profile/eu.model-v1:0",
    "tinker://0b1c/sampler_weights/final",
    "http-model",
]


def config(**sections: Any) -> dict[str, Any]:
    target = {"entrypoint": "app:agent", "components": {"a": "app:agent"}}
    return {"target": target, "dataset": {"path": "d.jsonl"}, **sections}


def model_parameter(**fields: Any) -> dict[str, Any]:
    return {"name": "a.model", "kind": "model", "component": "a", "attr": "model", **fields}


# -- a training config -------------------------------------------------------------


@pytest.mark.parametrize("provider", ["huggingface", "openai", "a-provider-of-my-own"])
@pytest.mark.parametrize("address", ADDRESSES)
def test_a_config_cannot_send_the_judge_to_an_address(provider: str, address: str) -> None:
    with pytest.raises(TrainingConfigError, match="judge.model must be a model name"):
        parse_training_config(config(judge={"provider": provider, "model": address}))


@pytest.mark.parametrize("address", ADDRESSES)
def test_a_config_cannot_try_an_address_as_the_agents_model(address: str) -> None:
    raw = config(parameters=[model_parameter(candidates=["small", address])])
    with pytest.raises(TrainingConfigError, match="a candidate must be a model name"):
        parse_training_config(raw)


@pytest.mark.parametrize("name", NAMES)
def test_a_config_may_name_any_model(name: str) -> None:
    raw = config(
        judge={"provider": "huggingface", "model": name},
        parameters=[model_parameter(candidates=[name])],
    )
    parsed = parse_training_config(raw)
    assert parsed.judge is not None and parsed.judge.model == name
    assert parsed.parameters[0].candidates == [name]


def test_an_address_in_a_prompt_is_only_text() -> None:
    prompt = "Send people to https://example.com/help."
    raw = config(parameters=[model_parameter(kind="prompt", candidates=[prompt])])
    assert parse_training_config(raw).parameters[0].candidates == [prompt]


def test_train_check_reports_the_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    judge = {"provider": "huggingface", "model": ADDRESSES[0]}
    (tmp_path / "train.json").write_text(json.dumps(config(judge=judge)))
    assert cli.main(["train", "train.json", "--check"]) == 1
    assert "judge.model must be a model name" in "".join(capsys.readouterr())


# -- a tuned file ------------------------------------------------------------------


def tuned(tmp_path: Path, **values: Any) -> Path:
    path = tmp_path / "tuned.json"
    path.write_text(json.dumps(values))
    return path


def framework_agent(model: str = "small", **fields: Any) -> tuple[SimpleNamespace, SearchSpace]:
    """An agent whose ``model`` is a plain string, as most frameworks' agents have."""
    agent = SimpleNamespace(model=model, prompt="Be brief.")

    def bound(name: str, kind: ParameterKind, **more: Any) -> Parameter:
        return Parameter(
            name=f"agent.{name}",
            kind=kind,
            getter=lambda: getattr(agent, name),
            setter=lambda value: setattr(agent, name, value),
            **more,
        )

    space = SearchSpace(
        [bound("prompt", ParameterKind.PROMPT), bound("model", ParameterKind.MODEL, **fields)]
    )
    return agent, space


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("address", ADDRESSES)
def test_a_tuned_file_cannot_send_an_agent_to_an_address(
    tmp_path: Path, address: str, strict: bool
) -> None:
    agent, space = framework_agent()
    path = tuned(tmp_path, agent={"prompt": "Be exact.", "model": address})
    with pytest.raises(ConfigApplyError, match="web address, not a model name") as caught:
        space.apply(load_tuned_config(path), strict=strict)
    assert list(caught.value.out_of_bounds) == ["agent.model"]
    assert (agent.model, agent.prompt) == ("small", "Be brief.")  # nothing was written


@pytest.mark.parametrize("name", NAMES)
def test_a_tuned_file_may_name_any_model(name: str) -> None:
    agent, space = framework_agent()
    space.apply({"agent.model": name, "agent.prompt": "See https://example.com."})
    assert (agent.model, agent.prompt) == (name, "See https://example.com.")


def test_a_lenient_apply_still_skips_and_still_ignores_the_candidates() -> None:
    agent, space = framework_agent(candidates=["small", "large"])
    space.apply({"agent.gone": 1, "agent.model": "other"}, strict=False)
    assert agent.model == "other"


@pytest.mark.parametrize("strict", [True, False])
def test_an_address_the_code_names_can_be_applied(strict: bool) -> None:
    server, spare = ADDRESSES[:2]
    agent, space = framework_agent(server)
    space.apply({"agent.model": server}, strict=strict)  # what it holds already
    listed, choices = framework_agent(candidates=["small", spare])
    choices.apply({"agent.model": spare}, strict=strict)
    assert (agent.model, listed.model) == (server, spare)


def test_a_restore_puts_back_an_address_the_code_gave() -> None:
    agent, space = framework_agent(ADDRESSES[0], candidates=["small"])
    before = space.snapshot()
    space.apply({"agent.model": "small"})
    space.restore(before)
    assert agent.model == ADDRESSES[0]


def test_a_flaky_getter_does_not_let_an_address_through() -> None:
    def broken() -> Any:
        raise RuntimeError("not now")

    parameter = Parameter("a.model", ParameterKind.MODEL, getter=broken, setter=lambda value: None)
    assert parameter.violation(ADDRESSES[0]) is not None
    assert parameter.violation("large") is None


@pytest.mark.parametrize("address", [ADDRESSES[0], f"huggingface:{ADDRESSES[1]}"])
@pytest.mark.parametrize(
    "key", ["boss.model", "boss.agent.helper.model", "boss.router.quick.model"]
)
def test_a_harness_agent_is_not_built_with_an_address(
    tmp_path: Path, key: str, address: str
) -> None:
    helper = Agent(name="helper", model=HuggingFaceProvider("org/small", client=object()))
    path = tuned(tmp_path, **{key: address})
    with pytest.raises(ConfigApplyError, match="web address, not a model name"):
        Agent(
            name="boss",
            model=HuggingFaceProvider("org/model", client=object()),
            tools=[helper.as_tool()],
            router=Router(ScriptedDecisions(), [Route("quick", "A greeting.", model="org/quick")]),
            tuned=path,
        )


def test_a_real_agent_keeps_its_model(tmp_path: Path) -> None:
    agent = Agent(name="helper", model=ScriptedProvider())
    target = OptimizableAgent.from_agent(agent, component_name="helper")
    with pytest.raises(ConfigApplyError):
        target.apply(load_tuned_config(tuned(tmp_path, helper={"model": ADDRESSES[0]})))
    assert agent.model_id == ScriptedProvider().model


# -- the provider ------------------------------------------------------------------


class Hub:
    """Stands in for ``InferenceClient`` and ``AsyncInferenceClient``; notes the models asked."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def chat_completion(self, messages: Any, *, model: str, max_tokens: int, **more: Any) -> Any:
        self.asked.append(model)
        message = SimpleNamespace(role="assistant", content="Hello.", tool_calls=None)
        choice = SimpleNamespace(index=0, finish_reason="stop", message=message)
        return SimpleNamespace(model=model, choices=[choice], usage=None)


class AsyncHub(Hub):
    async def chat_completion(self, messages: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return Hub.chat_completion(self, messages, **kwargs)


ASK = [Message.user("Hello?")]


def test_a_call_cannot_send_the_token_to_an_address() -> None:
    hub, later = Hub(), AsyncHub()
    provider = HuggingFaceProvider("org/model", client=hub, async_client=later)
    with pytest.raises(ValueError, match="not a web address"):
        provider.respond(ASK, model=ADDRESSES[0])
    with pytest.raises(ValueError, match="not a web address"):
        asyncio.run(provider.arespond(ASK, model=ADDRESSES[0]))
    provider.model = ADDRESSES[0]
    with pytest.raises(ValueError, match="not a web address"):
        provider.complete("Hello?")
    assert hub.asked == later.asked == []


def test_the_code_can_build_the_provider_for_its_own_endpoint() -> None:
    hub, endpoint = Hub(), "https://endpoint.example.com"
    provider = HuggingFaceProvider(endpoint, client=hub)
    assert provider.complete("Hello?") == provider.respond(ASK).text == "Hello."
    assert provider.respond(ASK, model="org/other").text == "Hello."
    with pytest.raises(ValueError, match="not a web address"):
        provider.respond(ASK, model=ADDRESSES[0])  # another server
    assert hub.asked == [endpoint, endpoint, "org/other"]
