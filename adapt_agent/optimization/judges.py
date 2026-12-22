"""Provider-specific :class:`~adapt_agent.optimization.judge.LLMJudge` subclasses.

These are thin conveniences: each wires a vendor
:class:`~adapt_agent.optimization.providers.ModelProvider` into an
:class:`LLMJudge` so you can write ``ClaudeJudge(model=...)`` instead of
constructing a provider by hand. They inherit every capability of ``LLMJudge``
(scoring, pairwise comparison, critique, prompt improvement, ``as_metric``) and
differ only in which provider backs them.

All judges stay import-safe: the vendor SDK is imported lazily by the provider on
first use, so ``from adapt_agent.optimization.judges import ClaudeJudge`` works
with nothing installed.

Example::

    from adapt_agent.optimization.judges import ClaudeJudge, OpenAIJudge, GeminiJudge

    judge = ClaudeJudge(model="claude-opus-5-5")        # ANTHROPIC_API_KEY from env
    judge.score("What is 2+2?", "4", "4").score          # -> ~1.0

    # Use a different vendor for grading vs. the agent under optimization:
    grader = GeminiJudge(model="gemini-3.8-flash")
    harness = EvaluationHarness([grader.as_metric()], primary_metric="llm_judge")

Each judge's default model comes from the one table of defaults in
:mod:`adapt_agent.optimization.providers` (``DEFAULT_MODELS``), so the two
modules cannot drift apart.
"""

from __future__ import annotations

import inspect
from typing import Any

from adapt_agent.optimization.judge import _DEFAULT_RUBRIC, LLMJudge
from adapt_agent.optimization.providers import (
    ANTHROPIC_DEFAULT_MODEL,
    AZURE_OPENAI_DEFAULT_DEPLOYMENT,
    BEDROCK_DEFAULT_MODEL,
    COHERE_DEFAULT_MODEL,
    GEMINI_DEFAULT_MODEL,
    GROQ_DEFAULT_MODEL,
    HUGGINGFACE_DEFAULT_MODEL,
    MISTRAL_DEFAULT_MODEL,
    OLLAMA_DEFAULT_MODEL,
    OPENAI_DEFAULT_MODEL,
    OPENROUTER_DEFAULT_MODEL,
    TOGETHER_DEFAULT_MODEL,
    AnthropicProvider,
    AzureOpenAIProvider,
    BedrockProvider,
    CohereProvider,
    GeminiProvider,
    GroqProvider,
    HuggingFaceProvider,
    MistralProvider,
    ModelProvider,
    OllamaProvider,
    OpenAIProvider,
    OpenAIResponsesProvider,
    OpenRouterProvider,
    TogetherProvider,
)

#: The judge-level keyword arguments, read off LLMJudge's signature (see split_kwargs).
_JUDGE_KW = frozenset(inspect.signature(LLMJudge.__init__).parameters) - {"self", "complete"}


def split_kwargs(kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Partition kwargs into (judge_kwargs, provider_kwargs).

    The judge-level arguments are everything :class:`LLMJudge` takes except
    ``complete``, which the provider-specific constructors supply themselves,
    and they are forwarded to it verbatim. The set is read off the signature
    rather than listed by hand: the hand-written list silently omitted
    ``retry``, so ``AnthropicJudge(retry=...)`` passed it to the *provider*
    and raised ``TypeError``, from all 13 provider judges. A list kept in step
    by hand in a second file falls behind again; derived, it cannot.

    This is safe because the two constructors share no parameter names. A test
    pins that, since an overlap would silently send an argument to the wrong
    one.
    """
    judge_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in _JUDGE_KW}
    return judge_kw, kwargs


class ProviderJudge(LLMJudge):
    """Base for provider-specific judges.

    Subclasses set :attr:`provider_cls`; the constructor instantiates it with the
    given model/credentials and hands it to :class:`LLMJudge`. Judge-level options
    (``rubric``, ``pass_threshold``, ``scale``, ``max_failures``, ``on_error``,
    ``adversarial``, ``score_is_normalized``) and provider options (``api_key``,
    ``temperature``, ``client``, ...) may be mixed freely as keyword arguments.

    Model precedence: an explicit ``model`` argument (positional or keyword) wins
    over the class :attr:`default_model`.
    """

    # Each concrete subclass sets a provider class; annotation-only, so the base never has one.
    provider_cls: type[ModelProvider]
    default_model: str | None = None

    def __init__(self, model: str | None = None, **kwargs: Any):
        judge_kw, provider_kw = split_kwargs(dict(kwargs))
        chosen = model if model is not None else provider_kw.get("model")
        if chosen is None:
            chosen = self.default_model
        if chosen is not None:
            provider_kw["model"] = chosen
        provider = self.provider_cls(**provider_kw)
        super().__init__(provider, **judge_kw)

    @property
    def provider(self) -> ModelProvider:
        """The underlying provider instance (the judge's ``complete`` target)."""
        return self.complete  # type: ignore[return-value]


class ClaudeJudge(ProviderJudge):
    """LLM judge backed by Anthropic Claude."""

    provider_cls = AnthropicProvider
    default_model = ANTHROPIC_DEFAULT_MODEL


# Backwards/everyday-friendly alias.
AnthropicJudge = ClaudeJudge


class OpenAIJudge(ProviderJudge):
    """LLM judge backed by OpenAI."""

    provider_cls = OpenAIProvider
    default_model = OPENAI_DEFAULT_MODEL


class OpenAIResponsesJudge(ProviderJudge):
    """LLM judge backed by OpenAI's Responses API."""

    provider_cls = OpenAIResponsesProvider
    default_model = OPENAI_DEFAULT_MODEL


class AzureOpenAIJudge(ProviderJudge):
    """LLM judge backed by Azure OpenAI (``model`` is the deployment name)."""

    provider_cls = AzureOpenAIProvider
    default_model = AZURE_OPENAI_DEFAULT_DEPLOYMENT


class GeminiJudge(ProviderJudge):
    """LLM judge backed by Google Gemini."""

    provider_cls = GeminiProvider
    default_model = GEMINI_DEFAULT_MODEL


# Friendly alias.
GoogleJudge = GeminiJudge


class MistralJudge(ProviderJudge):
    """LLM judge backed by Mistral."""

    provider_cls = MistralProvider
    default_model = MISTRAL_DEFAULT_MODEL


class CohereJudge(ProviderJudge):
    """LLM judge backed by Cohere."""

    provider_cls = CohereProvider
    default_model = COHERE_DEFAULT_MODEL


class GroqJudge(ProviderJudge):
    """LLM judge backed by Groq (OpenAI-compatible)."""

    provider_cls = GroqProvider
    default_model = GROQ_DEFAULT_MODEL


class TogetherJudge(ProviderJudge):
    """LLM judge backed by Together AI (OpenAI-compatible)."""

    provider_cls = TogetherProvider
    default_model = TOGETHER_DEFAULT_MODEL


class OpenRouterJudge(ProviderJudge):
    """LLM judge backed by OpenRouter (OpenAI-compatible)."""

    provider_cls = OpenRouterProvider
    default_model = OPENROUTER_DEFAULT_MODEL


class OllamaJudge(ProviderJudge):
    """LLM judge backed by a local Ollama server (OpenAI-compatible)."""

    provider_cls = OllamaProvider
    default_model = OLLAMA_DEFAULT_MODEL


class BedrockJudge(ProviderJudge):
    """LLM judge backed by AWS Bedrock (Converse API)."""

    provider_cls = BedrockProvider
    default_model = BEDROCK_DEFAULT_MODEL


class HuggingFaceJudge(ProviderJudge):
    """LLM judge backed by the Hugging Face Inference API."""

    provider_cls = HuggingFaceProvider
    default_model = HUGGINGFACE_DEFAULT_MODEL


#: Registry of provider-specific judges, keyed by short name.
JUDGE_REGISTRY: dict[str, type[ProviderJudge]] = {
    "anthropic": ClaudeJudge,
    "claude": ClaudeJudge,
    "openai": OpenAIJudge,
    "openai_responses": OpenAIResponsesJudge,
    "azure_openai": AzureOpenAIJudge,
    "gemini": GeminiJudge,
    "google": GeminiJudge,
    "mistral": MistralJudge,
    "cohere": CohereJudge,
    "groq": GroqJudge,
    "together": TogetherJudge,
    "openrouter": OpenRouterJudge,
    "ollama": OllamaJudge,
    "bedrock": BedrockJudge,
    "huggingface": HuggingFaceJudge,
}


def get_judge(provider: str, model: str | None = None, **kwargs: Any) -> LLMJudge:
    """Construct a provider-specific judge by name.

    Args:
        provider: One of :data:`JUDGE_REGISTRY` (e.g. ``"claude"``, ``"openai"``,
            ``"gemini"``).
        model: Model identifier (defaults to the provider's recommended model).
        **kwargs: Mixed judge/provider keyword arguments.
    """
    key = provider.lower()
    cls = JUDGE_REGISTRY.get(key)
    if cls is None:
        raise KeyError(f"Unknown judge provider {provider!r}. Available: {sorted(JUDGE_REGISTRY)}")
    return cls(model=model, **kwargs)


__all__ = [
    "ProviderJudge",
    "ClaudeJudge",
    "AnthropicJudge",
    "OpenAIJudge",
    "OpenAIResponsesJudge",
    "AzureOpenAIJudge",
    "GeminiJudge",
    "GoogleJudge",
    "MistralJudge",
    "CohereJudge",
    "GroqJudge",
    "TogetherJudge",
    "OpenRouterJudge",
    "OllamaJudge",
    "BedrockJudge",
    "HuggingFaceJudge",
    "JUDGE_REGISTRY",
    "get_judge",
    "_DEFAULT_RUBRIC",
]
