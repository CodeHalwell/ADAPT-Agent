"""Provider-agnostic model access for the evaluation / optimization stack.

Everything that needs an LLM -- the :class:`~adapt_agent.optimization.judge.LLMJudge`
for scoring and prompt improvement, and any LLM-driven proposer -- talks to a
:class:`ModelProvider`, never to a vendor SDK directly. A provider exposes one
method, :meth:`ModelProvider.complete` (``prompt -> text``), and is itself
callable, so it is a drop-in for the ``Callable[[str], str]`` completion function
used throughout this package.

This keeps ``adapt_agent`` import-safe and dependency-free: importing this module
imports no vendor SDK. Concrete providers import their SDK *lazily* on first use,
exactly like the framework adapters. Register your own with :func:`register_provider`
and select by name with :func:`get_provider`.

A completion that the model did not finish is never returned as if it were an
answer. A response cut off at the token limit raises :class:`TruncatedResponseError`,
a safety refusal raises :class:`RefusedResponseError`, and a response with no
text at all raises :class:`EmptyResponseError` -- all subclasses of
:class:`ProviderResponseError`. Returning ``""`` or a half-written JSON object
instead lets a caller such as the judge score it, and a truncated grade is not
a grade.

Token usage is recorded without changing the ``-> str`` contract:
:attr:`ModelProvider.last_usage` holds the latest call's counts and
:attr:`ModelProvider.usage` accumulates them, for every provider that reports
it (Anthropic, OpenAI and OpenAI-compatible, Gemini, Bedrock, Mistral, Cohere,
Hugging Face).

Examples::

    from adapt_agent.optimization.providers import get_provider, CallableProvider

    # Vendor-backed (SDK imported lazily, API key from env or argument):
    provider = get_provider("anthropic", model="claude-opus-5-5")
    provider("Say hello")            # -> "Hello!"
    provider.usage                   # -> TokenUsage(input_tokens=..., ...)

    # Wrap any function you already have (or a deterministic stub in tests):
    provider = CallableProvider(lambda prompt: "stub answer")

    from adapt_agent.optimization import LLMJudge
    judge = LLMJudge(provider)        # providers are accepted anywhere a
                                      # completion function is.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import importlib
import inspect
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from adapt_agent.core.messages import (
    Message,
    ModelResponse,
    RawBlock,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    parse_arguments,
)
from adapt_agent.optimization.pricing import usage_cost

logger = logging.getLogger(__name__)

# -- default model identifiers -------------------------------------------------
#
# The single place every default model ID lives; ``judges.py`` imports these
# rather than repeating them, so a refresh is one edit.
#
# How to refresh: only change a value on evidence of the vendor's *current* ID,
# never from memory. Good evidence, in order: the vendor's own model list
# (Anthropic ``client.models.list()``, the OpenAI ``ChatModel`` literal in
# ``openai/types/shared/chat_model.py``), then a default the vendor's own SDK
# ships (``agents.models.default_models.get_default_model()`` in the OpenAI
# Agents SDK, ``google.adk.agents.llm_agent.LlmAgent.DEFAULT_MODEL`` in Google
# ADK). Then run ``tests/test_provider_sdk_contracts.py`` with the SDKs installed.
# Values marked "unverified" were carried forward because no such evidence was
# available when this table was last refreshed; they may be stale.

#: Anthropic: Claude Opus 5.5, the current Opus.
ANTHROPIC_DEFAULT_MODEL = "claude-opus-5-5"
#: OpenAI: the OpenAI Agents SDK's own default model; listed in the openai
#: SDK's ``ChatModel`` type (openai 3.66).
OPENAI_DEFAULT_MODEL = "gpt-5.6-luna"
#: Azure OpenAI takes a *deployment* name the operator chose, so there is no
#: default: pass ``model=`` or set ``AZURE_OPENAI_DEPLOYMENT``.
AZURE_OPENAI_DEFAULT_DEPLOYMENT: str | None = None
#: Google: the current Flash model. ``gemini-3.5-flash`` (the previous default
#: here) is deprecated and silently re-routed to another model by the API, so
#: a run "on 3.5" was no longer a run on 3.5.
GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"
#: Mistral: the rolling alias the mistralai SDK's own examples use (3.11).
MISTRAL_DEFAULT_MODEL = "mistral-large-latest"
#: Cohere: Command A, the model the cohere SDK's own v2 chat reference uses.
COHERE_DEFAULT_MODEL = "command-a-03-2025"
#: No default. Groq's catalogue turns over quickly and the id that used to be
#: the default here (``llama-3.3-70b-versatile``) has been reported retired;
#: a guessed id fails every call with a 404. Pass ``model=``.
GROQ_DEFAULT_MODEL: str | None = None
#: No default. Together retired the previous default
#: (``meta-llama/Llama-3.3-70B-Instruct-Turbo``) from serverless. Pass ``model=``.
TOGETHER_DEFAULT_MODEL: str | None = None
#: No default: OpenRouter is a gateway to other vendors' models, so there is
#: no model that is "OpenRouter's". Pass ``model=`` (``vendor/model``).
OPENROUTER_DEFAULT_MODEL: str | None = None
#: No default: an Ollama server serves whatever was pulled onto it. Pass ``model=``.
OLLAMA_DEFAULT_MODEL: str | None = None
#: Bedrock (``bedrock-runtime`` Converse): Claude Opus 5.5 through the global
#: cross-region inference profile, as listed in Anthropic's Bedrock model
#: table. Current models are not invocable by bare model id (on-demand
#: throughput is refused), so the id carries a profile prefix; use
#: ``us.``/``eu.``/... instead of ``global.`` to pin a geography.
BEDROCK_DEFAULT_MODEL = "global.anthropic.claude-opus-5-5"
#: No default: which Hub models are served depends on the inference provider
#: behind the account, so no single id is safe to assume. Pass ``model=``.
HUGGINGFACE_DEFAULT_MODEL: str | None = None

#: The default model of every provider that has one, keyed by provider name.
DEFAULT_MODELS: dict[str, str] = {
    "anthropic": ANTHROPIC_DEFAULT_MODEL,
    "openai": OPENAI_DEFAULT_MODEL,
    "gemini": GEMINI_DEFAULT_MODEL,
    "mistral": MISTRAL_DEFAULT_MODEL,
    "cohere": COHERE_DEFAULT_MODEL,
    "bedrock": BEDROCK_DEFAULT_MODEL,
}

#: Providers with no default model: constructing one without ``model=`` raises
#: ``ValueError`` rather than sending a guessed id that fails on every call.
MODEL_REQUIRED_PROVIDERS: frozenset[str] = frozenset(
    {"azure_openai", "groq", "together", "openrouter", "ollama", "huggingface"}
)


def _require_model(provider: str, model: str | None, hint: str) -> str:
    """``model``, or a ``ValueError`` explaining that ``provider`` has no default."""
    if isinstance(model, str) and model.strip():
        return model
    raise ValueError(
        f"The {provider!r} provider has no default model: {hint} "
        f"(for example {provider}:<model> on the command line, model=... in code, "
        f"or judge.model in a training config)."
    )


#: Substrings identifying Anthropic models that reject user-set sampling
#: parameters (``temperature`` / ``top_p`` / ``top_k``) with a 400 error.
#:
#: This is the *secondary* guard. The primary one is the installed SDK itself:
#: a sampling parameter is only sent when the SDK's ``messages.create`` accepts
#: it (see :func:`_accepts_keyword`), and current SDKs accept none of them. The
#: list only matters for an older SDK that still takes ``temperature`` while
#: the model behind it refuses it. It covers Opus 4.7 and later, the whole
#: Fable / Mythos line, and the 5-series Sonnet and Haiku (which reject any
#: non-default value).
_NO_SAMPLING_MODEL_MARKERS: tuple[str, ...] = (
    "opus-4-7",
    "opus-4-8",
    "opus-5",  # opus-5, opus-5-5, ...
    "sonnet-5",  # sonnet-5, sonnet-5-5, ...
    "haiku-5",  # haiku-5-5, ...
    "fable-5",  # fable-5, fable-5-1, fable-5-2, ...
    "mythos",
)


def _model_rejects_sampling(model: str | None) -> bool:
    """Return ``True`` if ``model`` rejects user-set sampling parameters.

    Matched case-insensitively against :data:`_NO_SAMPLING_MODEL_MARKERS`.
    """
    if not model:
        return False
    lowered = model.lower()
    return any(marker in lowered for marker in _NO_SAMPLING_MODEL_MARKERS)


def _sampling_error(exc: Exception) -> bool:
    """Heuristic: does ``exc`` look like a 400/invalid-request about sampling?

    Detects errors raised by an SDK when ``temperature`` / ``top_p`` / ``top_k``
    are unsupported, so the call can be retried once without those params.
    A local ``TypeError`` for an unknown keyword is deliberately *not* matched:
    that is a mismatch between this module and the installed SDK, prevented
    up front by :func:`_accepts_keyword`, and retrying would hide it.
    """
    if isinstance(exc, TypeError):
        return False
    text = str(exc).lower()
    mentions_param = any(p in text for p in ("temperature", "top_p", "top_k", "top-p", "top-k"))
    looks_like_400 = any(
        token in text
        for token in ("400", "invalid_request", "invalid request", "unsupported", "not supported")
    )
    return mentions_param and looks_like_400


_SAMPLING_KEYS: tuple[str, ...] = ("temperature", "top_p", "top_k")


def _call_with_sampling_retry(fn: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    """Call ``fn(**kwargs)``; on a sampling-related 400, retry once without them.

    Never lets a sampling parameter crash a completion: if the SDK raises an
    error that looks like an invalid-request about ``temperature`` / ``top_p`` /
    ``top_k`` (see :func:`_sampling_error`), the offending keys are stripped and
    the call is retried exactly once. Any other error propagates unchanged.
    """
    try:
        return fn(**kwargs)
    except Exception as exc:  # noqa: BLE001 - re-raised unless it is a sampling error
        retry = _strip_sampling(kwargs) if _sampling_error(exc) else None
        if retry is None:
            raise
        logger.warning(
            "SDK rejected sampling params (%s); retrying without temperature/top_p/top_k.",
            exc,
        )
        return fn(**retry)


def _strip_sampling(kwargs: dict[str, Any]) -> dict[str, Any] | None:
    """``kwargs`` without sampling keys, or ``None`` if it carried none.

    Sampling params may sit at the top level or nested inside a ``config``
    mapping (google-genai passes temperature/top_p/top_k inside ``config=``).
    """
    nested = kwargs.get("config")
    has_top_level = any(key in kwargs for key in _SAMPLING_KEYS)
    has_nested = isinstance(nested, dict) and any(key in nested for key in _SAMPLING_KEYS)
    if not has_top_level and not has_nested:
        return None
    retry = {k: v for k, v in kwargs.items() if k not in _SAMPLING_KEYS}
    if isinstance(retry.get("config"), dict):
        retry["config"] = {k: v for k, v in retry["config"].items() if k not in _SAMPLING_KEYS}
    return retry


def _rejected_param(exc: Exception) -> str | None:
    """The request parameter a 400 says is unsupported, if it names one.

    The OpenAI SDK carries it as ``exc.param``; otherwise the message is read
    for the shapes the API uses ("Unsupported parameter: 'max_tokens' ...",
    "'max_tokens' is not supported"). A message naming *two* parameters --
    "'max_tokens' is not supported ... use 'max_completion_tokens'" -- names
    the rejected one first, which is the one returned.
    """
    if isinstance(exc, TypeError):
        return None
    param = getattr(exc, "param", None)
    if isinstance(param, str) and param:
        return param
    text = str(exc)
    match = re.search(
        r"unsupported (?:parameter|value):\s*'([A-Za-z_]+)'|'([A-Za-z_]+)' is not supported",
        text,
        re.IGNORECASE,
    )
    if match:
        return match.group(1) or match.group(2)
    return None


_KEYWORD_KINDS = (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


def _accepted_keywords(fn: Any) -> frozenset[str] | None:
    """The keyword names ``fn`` accepts, or ``None`` if it accepts any.

    ``None`` also when the signature cannot be read (some builtins).

    Read from the signature rather than discovered by calling and catching
    ``TypeError``: a ``TypeError`` raised *inside* the call (an SDK rejecting a
    keyword, or a bug in a user's function) is indistinguishable from "this
    callable has no such parameter" once caught, and treating the first as the
    second is how an SDK upgrade turned into a judge that silently scored zero.
    Not cached: callables here are often per-call lambdas, and reading a
    signature costs far less than the network call it guards.
    """
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):  # builtins / C callables without a signature
        return None
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return None
    return frozenset(p.name for p in params if p.kind in _KEYWORD_KINDS)


def _accepts_keyword(fn: Any, name: str) -> bool:
    """Whether ``fn`` can be called with keyword ``name``."""
    accepted = _accepted_keywords(fn)
    return accepted is None or name in accepted


# -- typed response failures -----------------------------------------------------


class ProviderResponseError(RuntimeError):
    """The model answered, but not with a usable completion.

    Distinct from an HTTP or network error: the call succeeded and the model
    stopped for a reason that makes its text unusable as an answer. Messages
    never quote the model's text (``partial_text`` carries it), so a retry
    classifier reading the message cannot be steered by what the model wrote.

    Attributes:
        kind: ``"truncated"``, ``"refused"`` or ``"empty"``.
        provider: The provider name.
        model: The model identifier.
        stop_reason: The vendor's stop / finish reason, as reported.
        partial_text: Whatever text the model did produce (may be ``""``).
        usage: The call's token counts, when the provider reported them before
            it rejected the answer, or ``None``. Such a call is billed all the
            same, and the harness counts it against a run's budget.
    """

    kind: str = "invalid_response"

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        model: str = "",
        stop_reason: Any = None,
        partial_text: str = "",
        usage: TokenUsage | None = None,
    ):
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.stop_reason = stop_reason
        self.partial_text = partial_text
        self.usage = usage


class TruncatedResponseError(ProviderResponseError):
    """The model hit its output-token limit before finishing."""

    kind = "truncated"


class RefusedResponseError(ProviderResponseError):
    """The model (or the vendor's safety system) declined to answer."""

    kind = "refused"


class EmptyResponseError(ProviderResponseError):
    """The model finished without producing any text."""

    kind = "empty"


class StructuredOutputUnsupported(NotImplementedError):
    """This provider (or its installed SDK) cannot constrain output to a schema.

    Raised by :meth:`ModelProvider.complete_json` before any request is made,
    so a caller can fall back to plain :meth:`ModelProvider.complete`.
    """


class ToolCallingUnsupported(NotImplementedError):
    """This provider has no tool calling, so :meth:`ModelProvider.respond` is unavailable.

    Raised before any request is made. :attr:`ModelProvider.supports_tools`
    says in advance whether a provider implements it.
    """


@dataclass(frozen=True)
class SettingSpec:
    """A request setting a provider accepts and that is worth searching over.

    Returned by :meth:`ModelProvider.tunable_settings`, so an optimizer only
    searches values the model will take.

    Args:
        name: The setting as :meth:`ModelProvider.respond` takes it
            (``"effort"``, ``"temperature"``).
        candidates: Discrete values to try, if the setting is a choice.
        bounds: An inclusive ``(low, high)`` range, if it is numeric.
        step: Grid step for ``bounds``.
    """

    name: str
    candidates: tuple[Any, ...] | None = None
    bounds: tuple[float, float] | None = None
    step: float | None = None


# -- token usage ----------------------------------------------------------------


@dataclass
class TokenUsage:
    """Token counts for one call (``last_usage``) or a running total (``usage``).

    ``output_tokens`` includes reasoning / thinking tokens where the vendor
    bills them as output.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    #: What the tokens cost, in USD, when a price is registered for the model
    #: (:func:`adapt_agent.optimization.pricing.set_model_prices`); ``None``
    #: otherwise -- an unknown cost is not a cost of zero.
    cost_usd: float | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def plus(self, other: TokenUsage) -> TokenUsage:
        """The sum of two usages; the cost is known only if either part's is."""
        if self.cost_usd is None and other.cost_usd is None:
            cost = None
        else:
            cost = (self.cost_usd or 0.0) + (other.cost_usd or 0.0)
        return TokenUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.calls + other.calls,
            cost,
        )


class RateLimiter:
    """A thread-safe token bucket that keeps calls under a provider's rate limit.

    Retrying a 429 works, but every rejected request is a wasted round trip and
    a concurrent harness can spend most of its time backing off. This waits
    *before* sending instead.

    Args:
        requests_per_minute: Calls allowed per minute. A full minute's
            allowance may be used in a burst; after that calls are spaced.
        tokens_per_minute: Tokens (input + output) allowed per minute. Token
            counts are only known after a call, so they are debited then and
            the *next* calls wait until the bucket is back above zero.

    One limiter may be shared by several providers that draw on the same
    account limit: pass it as ``rate_limiter=`` to each.
    """

    def __init__(
        self,
        requests_per_minute: float | None = None,
        tokens_per_minute: float | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        for label, value in (
            ("requests_per_minute", requests_per_minute),
            ("tokens_per_minute", tokens_per_minute),
        ):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{label} must be a number, got {value!r}")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be greater than 0, got {value!r}")
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._requests = float(requests_per_minute or 0.0)
        self._tokens = float(tokens_per_minute or 0.0)
        self._updated = clock()
        #: Seconds callers have spent waiting, in total.
        self.waited = 0.0

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._updated)
        self._updated = now
        if self.requests_per_minute:
            rate = self.requests_per_minute / 60.0
            self._requests = min(self.requests_per_minute, self._requests + elapsed * rate)
        if self.tokens_per_minute:
            rate = self.tokens_per_minute / 60.0
            self._tokens = min(self.tokens_per_minute, self._tokens + elapsed * rate)

    def acquire(self) -> float:
        """Block until one more call is allowed; returns the seconds waited."""
        waited = 0.0
        while True:
            with self._lock:
                self._refill()
                wait = 0.0
                if self.requests_per_minute and self._requests < 1.0:
                    wait = (1.0 - self._requests) / (self.requests_per_minute / 60.0)
                if self.tokens_per_minute and self._tokens <= 0.0:
                    rate = self.tokens_per_minute / 60.0
                    wait = max(wait, (1.0 - self._tokens) / rate)
                if wait <= 0.0:
                    if self.requests_per_minute:
                        self._requests -= 1.0
                    self.waited += waited
                    return waited
            self._sleep(wait)
            waited += wait

    def record_tokens(self, tokens: float) -> None:
        """Debit the tokens a finished call used."""
        if not self.tokens_per_minute or tokens <= 0:
            return
        with self._lock:
            self._refill()
            self._tokens -= float(tokens)


def _rate_limited(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a provider's ``complete`` / ``complete_json`` / ``respond`` with its rate limiter."""

    @functools.wraps(fn)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        limiter = getattr(self, "rate_limiter", None)
        local = getattr(self, "_thread_local", None)
        if limiter is None or local is None or getattr(local, "in_call", False):
            return fn(self, *args, **kwargs)
        limiter.acquire()
        local.in_call = True  # a subclass calling super().complete() waits once
        try:
            return fn(self, *args, **kwargs)
        finally:
            local.in_call = False

    wrapper._adapt_rate_limited = True  # type: ignore[attr-defined]
    return wrapper


def _int(value: Any) -> int:
    """A token count as a non-negative int; anything unusable counts as 0.

    Floats are accepted because the Cohere SDK types its token counts as
    ``float`` (``9.0``); refusing them recorded every Cohere call as free.
    """
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float) and math.isfinite(value):
        return max(int(value), 0)
    return 0


def _require_anthropic_credentials(client: Any) -> None:
    """Refuse an Anthropic client the SDK built with nothing to authenticate with.

    The SDK constructs a client without a key and fails on the first request.
    Only a client that visibly has *none* of its credential sources is
    refused, and only for Anthropic's own endpoint: a gateway behind a custom
    ``base_url`` may not need a key at all.
    """
    missing = object()
    sources = [getattr(client, name, missing) for name in ("api_key", "auth_token", "credentials")]
    if sources[0] is missing or any(s is not None and s is not missing for s in sources):
        return
    if "anthropic.com" not in str(getattr(client, "base_url", "anthropic.com")):
        return
    raise ValueError(
        "The 'anthropic' provider needs credentials: set ANTHROPIC_API_KEY "
        "(or ANTHROPIC_AUTH_TOKEN), or pass api_key=."
    )


class ModelProvider(ABC):
    """Base class for provider-agnostic text completion.

    Subclasses implement :meth:`complete`. Instances are callable so they can be
    passed wherever a ``Callable[[str], str]`` completion function is expected
    (e.g. :class:`~adapt_agent.optimization.judge.LLMJudge`).

    Args:
        model: The model / deployment identifier this provider targets.
        temperature: Default sampling temperature; ``None`` sends none and
            leaves the model's own default in force.
        max_tokens: Default maximum tokens to generate (the class's
            :attr:`default_max_tokens` when omitted).
        system: Optional default system instruction applied to every call.
        timeout: Per-request timeout in **seconds**, handed to the vendor SDK
            client this provider builds (and applied to an injected Anthropic
            or OpenAI client). ``None`` keeps the SDK's own default, which is
            long -- ten minutes for Anthropic and OpenAI, none at all for
            ``google-genai`` -- so set one for unattended runs. A timed-out
            call is a transient error and is retried by the caller's
            :class:`~adapt_agent.optimization.retry.RetryPolicy`; bound the
            total with ``RetryPolicy(deadline=...)``.
        requests_per_minute: Stay under this many calls a minute by waiting
            before a call rather than being rejected after it (see
            :class:`RateLimiter`). ``None``: no limit.
        tokens_per_minute: The same for tokens (input + output).
        rate_limiter: A :class:`RateLimiter` to use instead -- share one
            between providers that draw on the same account limit.
    """

    name: str = "provider"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for method in ("complete", "complete_json", "respond"):
            fn = cls.__dict__.get(method)
            if callable(fn) and not getattr(fn, "_adapt_rate_limited", False):
                setattr(cls, method, _rate_limited(fn))

    #: Highest sampling temperature this provider's API accepts. Requested
    #: temperatures are clamped into ``[0, max_temperature]`` before the call.
    max_temperature: float = 2.0

    #: Output-token budget when the caller sets none.
    default_max_tokens: int = 1024

    #: The server-side context management (compaction, context editing) this
    #: provider's API can be asked for in :meth:`respond`, named by wire
    #: format (``"anthropic"``), or ``None`` when it has none. The agent
    #: harness reads it before sending its own ``context_management`` settings.
    context_editing: str | None = None

    def __init__(
        self,
        model: str,
        *,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        system: str | None = None,
        timeout: float | None = None,
        requests_per_minute: float | None = None,
        tokens_per_minute: float | None = None,
        rate_limiter: RateLimiter | None = None,
    ):
        if rate_limiter is not None and (
            requests_per_minute is not None or tokens_per_minute is not None
        ):
            raise ValueError(
                "pass either rate_limiter= or requests_per_minute=/tokens_per_minute=, not both"
            )
        if rate_limiter is None and (
            requests_per_minute is not None or tokens_per_minute is not None
        ):
            rate_limiter = RateLimiter(requests_per_minute, tokens_per_minute)
        #: Waits before each call so the provider's rate limit is not hit.
        self.rate_limiter: RateLimiter | None = rate_limiter
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
                raise ValueError(f"timeout must be a positive number of seconds, got {timeout!r}")
        self.model = model
        self.temperature = temperature
        self.max_tokens = self.default_max_tokens if max_tokens is None else max_tokens
        self.system = system
        self.timeout = None if timeout is None else float(timeout)
        #: Per-thread usage accumulator, so a caller can attribute tokens to
        #: its own call under concurrency (``last_usage`` is shared).
        self._thread_local = threading.local()
        #: Usage of the most recent completed call, or ``None``.
        self.last_usage: TokenUsage | None = None
        #: Running total across every call on this instance.
        self.usage = TokenUsage()
        self._usage_lock = threading.Lock()
        #: Set once the API rejected a sampling parameter for this model, so
        #: later calls stop sending it instead of paying a failed request each.
        self._sampling_rejected = False
        #: Set once the API rejected this instance's output-token parameter
        #: name; the alternative it accepted is used from then on.
        self._token_key_override: str | None = None

    @abstractmethod
    def complete(self, prompt: str, **overrides: Any) -> str:
        """Return a text completion for ``prompt``.

        ``overrides`` may include ``temperature``, ``max_tokens`` or ``system``
        to vary behaviour per call.

        Raises:
            ProviderResponseError: The model did not finish its answer
                (truncated, refused or empty).
        """

    def complete_json(self, prompt: str, schema: dict[str, Any], **overrides: Any) -> str:
        """Return a completion constrained to the JSON ``schema``, as JSON text.

        Returns the raw text (not a parsed object) so callers keep the exact
        completion for auditing and parse it the same way as free text.
        Providers whose SDK supports structured output override this; the base
        raises :class:`StructuredOutputUnsupported` without making a request.
        """
        raise StructuredOutputUnsupported(f"{type(self).__name__} has no structured output")

    @property
    def supports_structured_output(self) -> bool:
        """Whether :meth:`complete_json` is implemented by this class."""
        return type(self).complete_json is not ModelProvider.complete_json

    async def acomplete(self, prompt: str, **overrides: Any) -> str:
        """Async twin of :meth:`complete`.

        The base implementation runs :meth:`complete` on a worker thread: the
        event loop stays responsive, and usage accounting and remembered
        parameter rejections are shared with the synchronous path. Providers
        whose SDK has an async client (Anthropic, OpenAI and the
        OpenAI-compatible ones) override this to use it, so thousands of
        concurrent calls do not need thousands of threads.
        """
        return await asyncio.to_thread(self.complete, prompt, **overrides)

    async def _acall_remembering(
        self, fn: Callable[..., Any], kwargs: dict[str, Any], *, token_keys: tuple[str, ...] = ()
    ) -> Any:
        """Async twin of :meth:`_call_remembering` (same recoveries, same memory)."""
        if self.rate_limiter is not None:
            await asyncio.to_thread(self.rate_limiter.acquire)
        for _ in range(len(token_keys) + 2):
            try:
                return await fn(**kwargs)
            except Exception as exc:  # noqa: BLE001 - re-raised unless recoverable
                rejected = _rejected_param(exc)
                if self._swap_token_key(kwargs, rejected, token_keys) is not None:
                    continue
                stripped = _strip_sampling(kwargs) if _sampling_error(exc) else None
                if stripped is None:
                    raise
                self._sampling_rejected = True
                kwargs = stripped
        return await fn(**kwargs)

    def __call__(self, prompt: str, **overrides: Any) -> str:
        return self.complete(prompt, **overrides)

    # -- tool calling ----------------------------------------------------------

    def respond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        """One model turn over a conversation, with tools the model may call.

        This is the call an agent loop makes. Unlike :meth:`complete` it does
        not raise for a truncated or refused turn: every stop reason is
        reported in :attr:`ModelResponse.stop_reason
        <adapt_agent.core.messages.ModelResponse.stop_reason>`, and deciding
        what it means is the caller's job. Transport and API errors still
        raise, and so does a stop reason this module does not know
        (:class:`ProviderResponseError`), rather than being guessed at.

        Args:
            messages: The conversation so far, oldest first
                (:class:`~adapt_agent.core.messages.Message`). Blocks a
                provider produced are sent back to it verbatim.
            tools: The tools the model may call. The model is never forced to
                call one.
            system: The system prompt; this provider's ``system`` when omitted.
            **settings: Request settings. ``model`` and ``max_tokens``
                override this provider's for the call, and the settings named
                by :meth:`tunable_settings` are understood. Anything else is
                passed to the vendor API untouched.

        Raises:
            ToolCallingUnsupported: This provider has no tool calling (the
                base implementation, before any request is made).
        """
        raise ToolCallingUnsupported(f"{type(self).__name__} has no tool calling (respond)")

    async def arespond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        """Async twin of :meth:`respond`.

        The base implementation runs :meth:`respond` on a worker thread.
        Providers whose SDK has an async client override it.
        """
        if not self.supports_tools:
            raise ToolCallingUnsupported(f"{type(self).__name__} has no tool calling (respond)")
        return await asyncio.to_thread(
            self.respond, messages, tools=tools, system=system, **settings
        )

    @property
    def supports_tools(self) -> bool:
        """Whether :meth:`respond` is implemented by this class."""
        return type(self).respond is not ModelProvider.respond

    def tunable_settings(self) -> list[SettingSpec]:
        """The request settings worth searching over for this provider's model.

        Only settings the model accepts are listed: no ``temperature`` for a
        model that rejects sampling parameters, for example. Empty by default.
        """
        return []

    # -- helpers for subclasses ------------------------------------------------

    def _resolved(self, overrides: dict[str, Any]) -> dict[str, Any]:
        return {
            "temperature": overrides.get("temperature", self.temperature),
            "max_tokens": overrides.get("max_tokens", self.max_tokens),
            "system": overrides.get("system", self.system),
        }

    def _sampling(
        self, overrides: Mapping[str, Any], fn: Any = None, *, model: str | None = None
    ) -> dict[str, Any]:
        """Resolve sampling params (``temperature``/``top_p``) safely.

        Returns a dict containing only the sampling keys that should be sent to
        the SDK:

        * Models that reject user-set sampling (see
          :data:`_NO_SAMPLING_MODEL_MARKERS`), and models whose API already
          rejected it on this instance, get an EMPTY dict.
        * When ``fn`` (the SDK method about to be called) is given, a key its
          signature does not accept is left out: sending it would raise a local
          ``TypeError`` before any request is made.
        * Otherwise ``temperature`` is clamped into ``[0, max_temperature]`` and
          ``top_p`` (if supplied) into ``[0, 1]``. A requested temperature above
          the maximum is logged and clamped rather than crashing the call.
        """
        if self._sampling_rejected or _model_rejects_sampling(model or self.model):
            return {}

        temperature = overrides.get("temperature", self.temperature)
        result: dict[str, Any] = {}
        if temperature is not None:
            if temperature > self.max_temperature:
                logger.warning(
                    "Requested temperature %s exceeds max %s for model %r; clamping.",
                    temperature,
                    self.max_temperature,
                    self.model,
                )
            result["temperature"] = min(max(temperature, 0.0), self.max_temperature)

        top_p = overrides.get("top_p")
        if top_p is not None:
            result["top_p"] = min(max(top_p, 0.0), 1.0)
        if fn is not None:
            result = {k: v for k, v in result.items() if _accepts_keyword(fn, k)}
        return result

    def _call_remembering(
        self, fn: Callable[..., Any], kwargs: dict[str, Any], *, token_keys: tuple[str, ...] = ()
    ) -> Any:
        """Call ``fn(**kwargs)``, recovering once from a rejected parameter.

        Two rejections are recoverable, and both are *remembered* on this
        instance so the next call does not repeat the failed request:

        * a sampling parameter (``temperature`` / ``top_p`` / ``top_k``): the
          keys are dropped;
        * the output-token parameter, when ``token_keys`` names the
          alternatives (``("max_completion_tokens", "max_tokens")``): the
          value moves to the other name.

        Anything else propagates unchanged.
        """
        for _ in range(len(token_keys) + 2):
            try:
                return fn(**kwargs)
            except Exception as exc:  # noqa: BLE001 - re-raised unless recoverable
                rejected = _rejected_param(exc)
                swapped = self._swap_token_key(kwargs, rejected, token_keys)
                if swapped is not None:
                    logger.warning(
                        "%s rejected %r for model %r; using %r from now on.",
                        self.name,
                        rejected,
                        self.model,
                        swapped,
                    )
                    continue
                stripped = _strip_sampling(kwargs) if _sampling_error(exc) else None
                if stripped is None:
                    raise
                logger.warning(
                    "SDK rejected sampling params (%s); retrying without temperature/top_p/top_k "
                    "and not sending them again for model %r.",
                    exc,
                    self.model,
                )
                self._sampling_rejected = True
                kwargs = stripped
        return fn(**kwargs)

    def _swap_token_key(
        self, kwargs: dict[str, Any], rejected: str | None, token_keys: tuple[str, ...]
    ) -> str | None:
        """Move the token limit to the alternative key; return its new name."""
        if not rejected or rejected not in token_keys or rejected not in kwargs:
            return None
        alternatives = [k for k in token_keys if k != rejected]
        if not alternatives:
            return None
        replacement = alternatives[0]
        kwargs[replacement] = kwargs.pop(rejected)
        self._token_key_override = replacement
        return replacement

    def _record_usage(
        self, input_tokens: Any, output_tokens: Any, *, model: str | None = None
    ) -> TokenUsage:
        """Record one call's token counts in ``last_usage`` and ``usage``.

        Returns this call's usage, priced for ``model`` (this provider's model
        when omitted), so a caller need not read the shared ``last_usage``.
        """
        current = TokenUsage(_int(input_tokens), _int(output_tokens), 1)
        current.cost_usd = usage_cost(model or self.model, current)
        mine = getattr(self._thread_local, "usage", None)
        self._thread_local.usage = current if mine is None else mine.plus(current)
        with self._usage_lock:
            self.last_usage = current
            self.usage = self.usage.plus(current)
        if self.rate_limiter is not None:
            self.rate_limiter.record_tokens(current.total_tokens)
        return current

    def _reset_thread_usage(self) -> None:
        """Forget the calling thread's accumulated usage (see :meth:`_thread_usage`)."""
        self._thread_local.usage = None

    def _thread_usage(self) -> TokenUsage | None:
        """Usage recorded on the calling thread since :meth:`_reset_thread_usage`.

        ``last_usage`` is one slot shared by every thread using this provider,
        so under a concurrent harness it belongs to whichever call finished
        last. This is per thread: reset, call, read.
        """
        return getattr(self._thread_local, "usage", None)

    def _checked_text(
        self,
        text: Any,
        finish: Any,
        *,
        truncated: tuple[str, ...],
        refused: tuple[str, ...] = (),
        failed: tuple[str, ...] = (),
        finished: tuple[str, ...] | None = None,
    ) -> str:
        """Return ``text``, or raise the typed error its finish reason calls for.

        Shared by the providers whose response is ``(text, finish reason)``.
        The comparison is case-insensitive and blank text is always
        :class:`EmptyResponseError`. A missing reason is treated as finished.
        An *unrecognised* one is too, unless ``finished`` lists the reasons
        that mean a normal stop -- then anything else is a
        :class:`ProviderResponseError`, for vendors that keep adding ways for
        a generation to end badly.
        """
        body: str = text if isinstance(text, str) else ""
        reason = finish.lower() if isinstance(finish, str) else None
        if reason is not None and reason in refused:
            raise self._response_error(
                RefusedResponseError,
                f"withheld its output (finish reason {finish})",
                stop_reason=finish,
                partial_text=body,
            )
        if reason is not None and reason in truncated:
            raise self._response_error(
                TruncatedResponseError,
                f"stopped at its token limit (finish reason {finish}, max_tokens="
                f"{self.max_tokens}) before finishing; raise max_tokens",
                stop_reason=finish,
                partial_text=body,
            )
        unexpected = finished is not None and reason is not None and reason not in finished
        if reason is not None and (reason in failed or unexpected):
            raise self._response_error(
                ProviderResponseError,
                f"did not produce a usable completion (finish reason {finish})",
                stop_reason=finish,
                partial_text=body,
            )
        if not body.strip():
            raise self._response_error(
                EmptyResponseError, f"returned no text (finish reason {finish})", stop_reason=finish
            )
        return body

    def _response_error(
        self,
        cls: type[ProviderResponseError],
        detail: str,
        *,
        stop_reason: Any = None,
        partial_text: str = "",
        usage: TokenUsage | None = None,
    ) -> ProviderResponseError:
        return cls(
            f"{self.name} model {self.model!r} {detail}",
            provider=self.name,
            model=self.model,
            stop_reason=stop_reason,
            partial_text=partial_text,
            usage=usage,
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(model={self.model!r})"


def _configure_sdk_retries(client: Any, sdk_max_retries: int | None) -> Any:
    """Return ``client`` with the SDK's own retry count set to ``sdk_max_retries``.

    The SDKs retry 408/409/429/5xx twice by default, and the judge and the
    harness each run a :class:`~adapt_agent.optimization.retry.RetryPolicy`
    above them. Stacked, one row under a persistent 429 made nine HTTP calls
    with the backoff reset at every layer. The policy layer is the one that
    honours ``Retry-After``, classifies transients and excludes rows, so the SDK
    layer is turned off by default.

    Only applied to a client that reports an ``int`` ``max_retries`` and has
    ``with_options`` (the Anthropic and OpenAI clients); anything else -- a
    test double, another library -- is returned untouched. ``None`` leaves the
    client as configured.
    """
    if sdk_max_retries is None:
        return client
    current = getattr(client, "max_retries", None)
    if not isinstance(current, int) or isinstance(current, bool) or current == sdk_max_retries:
        return client
    with_options = getattr(client, "with_options", None)
    if not callable(with_options):
        return client
    return with_options(max_retries=sdk_max_retries)


def _configure_sdk_timeout(client: Any, timeout: float | None) -> Any:
    """Return an injected ``client`` with its request timeout set to ``timeout``.

    Only for a client that exposes ``with_options`` and a ``timeout`` (the
    Anthropic and OpenAI clients); anything else is returned untouched, and
    ``None`` leaves the client as configured.
    """
    if timeout is None or not hasattr(client, "timeout"):
        return client
    with_options = getattr(client, "with_options", None)
    if not callable(with_options):
        return client
    return with_options(timeout=timeout)


class CallableProvider(ModelProvider):
    """Adapt an existing ``Callable[[str], str]`` into a :class:`ModelProvider`.

    The most direct way to plug in a custom client, a cached function, or a
    deterministic stub in tests. The wrapped callable may optionally accept
    keyword overrides; those it does not accept (read from its signature) are
    not passed -- **except** that dropping ``system``, which callers such as
    :class:`~adapt_agent.optimization.judge.LLMJudge` use to carry the grading
    rubric, is logged rather than silent: a judge that grades without its rubric
    returns confident-looking scores indistinguishable from a working judge,
    which is a worse failure than a loud one.

    A ``TypeError`` raised *by* the callable propagates. It used to be caught
    and the call repeated without keywords, which ran the function twice and
    reported its own bug as "does not accept ``system``".
    """

    name = "callable"

    def __init__(self, fn: Callable[..., str], *, model: str = "callable", **kw: Any):
        super().__init__(model, **kw)
        if not callable(fn):
            raise TypeError("CallableProvider requires a callable")
        self._fn = fn

    def complete(self, prompt: str, **overrides: Any) -> str:
        accepted = _accepted_keywords(self._fn)
        if accepted is None:
            passed = overrides
        else:
            passed = {k: v for k, v in overrides.items() if k in accepted}
            if "system" in overrides and "system" not in passed:
                logger.warning(
                    "CallableProvider: the wrapped callable does not accept a "
                    "`system` keyword, so the system/rubric text for this call "
                    "was dropped and the completion was generated without it. "
                    "Give the callable a `system=None` parameter (or `**kwargs`) "
                    "to receive it -- see CompletionFn in adapt_agent.optimization.judge."
                )
        result = self._fn(prompt, **passed)
        return result if isinstance(result, str) else str(result)


class EchoProvider(ModelProvider):
    """Deterministic, offline provider that echoes a templated response.

    Useful for smoke tests and documentation examples where no network or API
    key is available. Never makes a network call.
    """

    name = "echo"

    def __init__(self, *, template: str = "{prompt}", model: str = "echo", **kw: Any):
        super().__init__(model, **kw)
        self.template = template

    def complete(self, prompt: str, **overrides: Any) -> str:
        # Only substitute when the placeholder is present, so templates that
        # contain literal braces (e.g. JSON) pass through untouched.
        if "{prompt}" in self.template:
            return self.template.replace("{prompt}", prompt)
        return self.template


class AnthropicProvider(ModelProvider):
    """Anthropic Claude provider (SDK imported lazily on first call).

    Requires the ``anthropic`` package and an API key (argument or
    ``ANTHROPIC_API_KEY``). A pre-built ``client`` may be injected to reuse a
    configured SDK client or for testing.

    What is sent is decided by the installed SDK: a parameter is only included
    when ``client.messages.create`` accepts it. Current SDKs take no sampling
    parameters at all, and the current models reject them, so none are sent.

    Args:
        sdk_max_retries: Retry count for the SDK's own retry layer (default
            ``0``; see :func:`_configure_sdk_retries`). Applied to an injected
            client too. ``None`` leaves the client as configured.
    """

    name = "anthropic"
    max_temperature = 1.0
    context_editing = "anthropic"
    #: Current models always think, and thinking counts against
    #: ``max_tokens``; a small budget truncates the answer.
    default_max_tokens = 16000

    def __init__(
        self,
        model: str = ANTHROPIC_DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        client: Any = None,
        async_client: Any = None,
        sdk_max_retries: int | None = 0,
        **kw: Any,
    ):
        super().__init__(model, **kw)
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._sdk_max_retries = sdk_max_retries
        self._client_injected = client is not None
        self._async_client = async_client
        self._client = (
            None
            if client is None
            else _configure_sdk_timeout(
                _configure_sdk_retries(client, sdk_max_retries), self.timeout
            )
        )

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import anthropic  # lazy: importing this module never needs the SDK
            except ImportError as exc:  # pragma: no cover - environment-dependent
                raise ImportError(
                    "AnthropicProvider requires the 'anthropic' package: " "pip install anthropic"
                ) from exc
            kwargs: dict[str, Any] = {"api_key": self._api_key}
            if self._sdk_max_retries is not None:
                kwargs["max_retries"] = self._sdk_max_retries
            if self.timeout is not None:
                kwargs["timeout"] = self.timeout
            client = anthropic.Anthropic(**kwargs)
            _require_anthropic_credentials(client)
            self._client = client
        return self._client

    def _get_async_client(self) -> Any:
        """The SDK's async client, or ``None`` when one cannot be derived.

        Built with the same settings as the sync client. When only a sync
        ``client`` was injected there is nothing to build an async twin from,
        so :meth:`acomplete` falls back to a worker thread.
        """
        if self._async_client is None and not self._client_injected:
            import anthropic  # lazy

            kwargs: dict[str, Any] = {"api_key": self._api_key}
            if self._sdk_max_retries is not None:
                kwargs["max_retries"] = self._sdk_max_retries
            if self.timeout is not None:
                kwargs["timeout"] = self.timeout
            async_client = anthropic.AsyncAnthropic(**kwargs)
            _require_anthropic_credentials(async_client)
            self._async_client = async_client
        return self._async_client

    async def acomplete(self, prompt: str, **overrides: Any) -> str:
        client = self._get_async_client()
        if client is None:
            return await super().acomplete(prompt, **overrides)
        acreate = client.messages.create
        cfg = self._resolved(overrides)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": cfg["max_tokens"],
            "messages": [{"role": "user", "content": prompt}],
            **self._sampling(overrides, acreate),
        }
        if cfg["system"]:
            kwargs["system"] = cfg["system"]
        try:
            message = await self._acall_remembering(acreate, kwargs)
        except ValueError as exc:
            if "streaming is required" not in str(exc).lower():
                raise
            return await super().acomplete(prompt, **overrides)  # the sync path streams
        return self._finish(message)

    def _request(self, prompt: str, overrides: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        cfg = self._resolved(overrides)
        create = self._get_client().messages.create
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": cfg["max_tokens"],
            "messages": [{"role": "user", "content": prompt}],
            **self._sampling(overrides, create),
        }
        if cfg["system"]:
            kwargs["system"] = cfg["system"]
        return create, kwargs

    def complete(self, prompt: str, **overrides: Any) -> str:
        create, kwargs = self._request(prompt, overrides)
        return self._finish(self._send(create, kwargs))

    def complete_json(self, prompt: str, schema: dict[str, Any], **overrides: Any) -> str:
        create, kwargs = self._request(prompt, overrides)
        if not _accepts_keyword(create, "output_config"):
            raise StructuredOutputUnsupported(
                "the installed anthropic SDK's messages.create has no output_config"
            )
        kwargs["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        return self._finish(self._send(create, kwargs))

    def _send(self, create: Any, kwargs: dict[str, Any], *, api: Any = None) -> Any:
        """Call ``messages.create``, streaming when the SDK insists on it.

        The SDK refuses a non-streaming request whose ``max_tokens`` could run
        past ten minutes (``ValueError: Streaming is required ...``) before
        anything is sent. A large ``max_tokens`` is a legitimate setting, so
        the same request goes through ``stream`` on ``api`` (the Messages API
        ``create`` belongs to; ``client.messages`` when omitted) and the final
        message is assembled from it.
        """
        try:
            return self._call_remembering(create, kwargs)
        except ValueError as exc:
            if "streaming is required" not in str(exc).lower():
                raise
            stream = getattr(
                api if api is not None else self._get_client().messages, "stream", None
            )
            if stream is None:
                raise

            def _streamed(**call_kwargs: Any) -> Any:
                with stream(**call_kwargs) as events:
                    return events.get_final_message()

            return self._call_remembering(_streamed, kwargs)

    def _finish(self, message: Any) -> str:
        """Check the stop reason, record usage, and return the text."""
        usage = getattr(message, "usage", None)
        if usage is not None:
            self._record_usage(
                getattr(usage, "input_tokens", 0), getattr(usage, "output_tokens", 0)
            )
        stop = getattr(message, "stop_reason", None)
        text = _join_text_blocks(getattr(message, "content", message))
        if stop == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None)
            raise self._response_error(
                RefusedResponseError,
                f"declined to answer (stop_reason=refusal, category={category!r})",
                stop_reason=stop,
                partial_text=text,
            )
        if stop in ("max_tokens", "model_context_window_exceeded"):
            raise self._response_error(
                TruncatedResponseError,
                f"stopped at its token limit (stop_reason={stop}, max_tokens="
                f"{self.max_tokens}) before finishing; raise max_tokens",
                stop_reason=stop,
                partial_text=text,
            )
        if isinstance(stop, str) and not text.strip():
            raise self._response_error(
                EmptyResponseError,
                f"returned no text (stop_reason={stop})",
                stop_reason=stop,
            )
        return text

    # -- tool calling ----------------------------------------------------------

    def respond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        """One Messages API turn with client tools (see :meth:`ModelProvider.respond`).

        ``effort`` is sent as ``output_config.effort``. The model is never
        forced to call a tool: current models reject a forced ``tool_choice``.

        ``betas`` (a list of beta names) sends the request to the SDK's beta
        Messages API, which is where server-side compaction
        (``context_management``) lives. The blocks it returns, ``compaction``
        blocks included, go back verbatim on the next request, and the tokens a
        compaction itself used are added to the usage: the API reports them
        apart from the top-level counts.
        """
        api = _anthropic_messages_api(self._get_client(), settings)
        kwargs, model = self._respond_request(api.create, messages, tools, system, settings)
        return self._parse_response(self._send(api.create, kwargs, api=api), model)

    async def arespond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        client = self._get_async_client()
        if client is None:
            return await super().arespond(messages, tools=tools, system=system, **settings)
        acreate = _anthropic_messages_api(client, settings).create
        kwargs, model = self._respond_request(acreate, messages, tools, system, settings)
        try:
            message = await self._acall_remembering(acreate, kwargs)
        except ValueError as exc:
            if "streaming is required" not in str(exc).lower():
                raise
            # The sync path streams; run it on a worker thread.
            return await super().arespond(messages, tools=tools, system=system, **settings)
        return self._parse_response(message, model)

    def tunable_settings(self) -> list[SettingSpec]:
        """``effort``, for the models that accept it.

        Not ``temperature``: current Claude models reject sampling parameters,
        and the newer API version rejects them on every model.
        """
        levels = _anthropic_effort_levels(self.model)
        return [SettingSpec("effort", candidates=levels)] if levels else []

    def _respond_request(
        self,
        create: Any,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        system: str | None,
        settings: Mapping[str, Any],
    ) -> tuple[dict[str, Any], str]:
        rest = dict(settings)
        model = rest.pop("model", None) or self.model
        max_tokens = rest.pop("max_tokens", None)
        effort = rest.pop("effort", None)
        betas = _beta_names(rest.pop("betas", None))
        sampling: dict[str, Any] = {
            key: rest.pop(key) for key in ("temperature", "top_p") if key in rest
        }
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "messages": _anthropic_messages(messages),
            **self._sampling(sampling, create, model=model),
        }
        system = self.system if system is None else system
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [_anthropic_tool(spec) for spec in tools]
        if effort is not None:
            config = rest.pop("output_config", None)
            rest["output_config"] = {
                **(dict(config) if isinstance(config, Mapping) else {}),
                "effort": effort,
            }
        if betas and _accepts_keyword(create, "betas"):
            kwargs["betas"] = betas
        elif betas:
            # A client without the beta API: the same request, flagged by header.
            headers = rest.pop("extra_headers", None)
            rest["extra_headers"] = {
                **(dict(headers) if isinstance(headers, Mapping) else {}),
                "anthropic-beta": ",".join(betas),
            }
        _pass_through(create, rest, kwargs)
        return kwargs, model

    def _parse_response(self, message: Any, model: str) -> ModelResponse:
        """A Messages API response as a :class:`ModelResponse`, its usage recorded."""
        usage = getattr(message, "usage", None)
        recorded = None
        if usage is not None:
            recorded = self._record_usage(*_anthropic_tokens(usage), model=model)
        blocks: list[Any] = []
        for item in getattr(message, "content", None) or ():
            payload = _block_json(item)
            kind = payload.get("type")
            if kind == "text" and isinstance(payload.get("text"), str):
                blocks.append(TextBlock(payload["text"], raw=payload))
            elif kind == "tool_use":
                blocks.append(
                    ToolUseBlock(
                        id=str(payload.get("id", "")),
                        name=str(payload.get("name", "")),
                        arguments=parse_arguments(payload.get("input")),
                        raw=payload,
                    )
                )
            else:
                blocks.append(RawBlock("anthropic", payload))
        stop = getattr(message, "stop_reason", None)
        if stop is None:
            reason = "tool_use" if any(isinstance(b, ToolUseBlock) for b in blocks) else "end_turn"
        else:
            known = _ANTHROPIC_STOP_REASONS.get(stop) if isinstance(stop, str) else None
            if known is None:
                raise self._response_error(
                    ProviderResponseError,
                    f"stopped for a reason this version does not know (stop_reason={stop!r})",
                    stop_reason=stop,
                    partial_text=_join_text_blocks(getattr(message, "content", [])),
                    usage=recorded,
                )
            reason = known
        answered = getattr(message, "model", None)
        return ModelResponse(
            tuple(blocks),
            reason,
            usage=recorded,
            model=answered if isinstance(answered, str) and answered else model,
            provider="anthropic",
        )


class OpenAIProvider(ModelProvider):
    """OpenAI Chat Completions provider (SDK imported lazily on first call).

    Requires the ``openai`` package and an API key (argument or
    ``OPENAI_API_KEY``). A pre-built ``client`` may be injected.

    Chat Completions rather than the Responses API on purpose: this class is
    also the base of every OpenAI-*compatible* gateway here (Groq, Together,
    OpenRouter, Ollama), which implement Chat Completions and not, in general,
    Responses. One request shape keeps all of them on one tested path.

    The output-token limit is sent as ``max_completion_tokens`` where the SDK
    accepts it (``max_tokens`` is deprecated there and rejected by reasoning
    models); OpenAI-compatible gateways keep ``max_tokens``, which is what they
    document. A 400 rejecting either name, or a sampling parameter, is
    recovered once and remembered for this instance.

    Args:
        sdk_max_retries: Retry count for the SDK's own retry layer (default
            ``0``; see :func:`_configure_sdk_retries`). ``None`` leaves an
            injected client as configured.
    """

    name = "openai"
    max_temperature = 2.0
    #: Reasoning models spend output tokens thinking before they answer.
    default_max_tokens = 16000
    #: Env var consulted for the API key (overridden by OpenAI-compatible subclasses).
    api_key_env = "OPENAI_API_KEY"
    #: Default base URL (``None`` -> the SDK default). Subclasses point this at
    #: OpenAI-compatible gateways (Groq, Together, Ollama, OpenRouter, ...).
    default_base_url: str | None = None
    #: Preferred name for the output-token limit.
    token_limit_param = "max_completion_tokens"
    #: Whether the endpoint implements ``response_format={"type": "json_schema"}``.
    supports_json_schema = True

    def __init__(
        self,
        model: str = OPENAI_DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any = None,
        async_client: Any = None,
        sdk_max_retries: int | None = 0,
        **kw: Any,
    ):
        super().__init__(model, **kw)
        self._api_key = api_key or os.environ.get(self.api_key_env)
        self._base_url = base_url or self.default_base_url
        self._sdk_max_retries = sdk_max_retries
        self._client_injected = client is not None
        self._async_client = async_client
        self._client = (
            None
            if client is None
            else _configure_sdk_timeout(
                _configure_sdk_retries(client, sdk_max_retries), self.timeout
            )
        )

    def _client_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self._sdk_max_retries is not None:
            kwargs["max_retries"] = self._sdk_max_retries
        if self.timeout is not None:
            kwargs["timeout"] = self.timeout
        return kwargs

    def _require_api_key(self) -> None:
        if not self._api_key and self.api_key_env != "OPENAI_API_KEY":
            # Given api_key=None the openai SDK falls back to OPENAI_API_KEY --
            # which would send the user's OpenAI key to another company's
            # endpoint. Refuse instead.
            raise ValueError(
                f"The {self.name!r} provider needs an API key: set {self.api_key_env} "
                "or pass api_key=. (OPENAI_API_KEY is not used for this provider.)"
            )

    def _get_client(self) -> Any:
        if self._client is None:
            self._require_api_key()
            try:
                import openai  # lazy
            except ImportError as exc:  # pragma: no cover - environment-dependent
                raise ImportError(
                    "OpenAIProvider requires the 'openai' package: pip install openai"
                ) from exc
            kwargs: dict[str, Any] = {"api_key": self._api_key, **self._client_kwargs()}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = openai.OpenAI(**kwargs)
        return self._client

    def _get_async_client(self) -> Any:
        """The SDK's async client, or ``None`` when one cannot be derived."""
        if self._async_client is None and not self._client_injected:
            self._async_client = self._build_async_client()
        return self._async_client

    def _build_async_client(self) -> Any:
        self._require_api_key()
        import openai  # lazy

        kwargs: dict[str, Any] = {"api_key": self._api_key, **self._client_kwargs()}
        if self._base_url:
            kwargs["base_url"] = self._base_url
        return openai.AsyncOpenAI(**kwargs)

    async def acomplete(self, prompt: str, **overrides: Any) -> str:
        client = self._get_async_client()
        if client is None:
            return await super().acomplete(prompt, **overrides)
        acreate = client.chat.completions.create
        cfg = self._resolved(overrides)
        messages = []
        if cfg["system"]:
            messages.append({"role": "system", "content": cfg["system"]})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            self._token_key(acreate): cfg["max_tokens"],
            **self._sampling(overrides, acreate),
        }
        response = await self._acall_remembering(
            acreate, kwargs, token_keys=("max_completion_tokens", "max_tokens")
        )
        return self._finish(response)

    def _token_key(self, create: Any) -> str:
        if self._token_key_override is not None:
            return self._token_key_override
        if self.token_limit_param != "max_tokens" and _accepts_keyword(
            create, self.token_limit_param
        ):
            return self.token_limit_param
        return "max_tokens"

    def _request(self, prompt: str, overrides: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        cfg = self._resolved(overrides)
        create = self._get_client().chat.completions.create
        messages = []
        if cfg["system"]:
            messages.append({"role": "system", "content": cfg["system"]})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            self._token_key(create): cfg["max_tokens"],
            **self._sampling(overrides, create),
        }
        return create, kwargs

    def _send(self, create: Any, kwargs: dict[str, Any]) -> str:
        response = self._call_remembering(
            create, kwargs, token_keys=("max_completion_tokens", "max_tokens")
        )
        return self._finish(response)

    def complete(self, prompt: str, **overrides: Any) -> str:
        create, kwargs = self._request(prompt, overrides)
        return self._send(create, kwargs)

    def complete_json(self, prompt: str, schema: dict[str, Any], **overrides: Any) -> str:
        create, kwargs = self._request(prompt, overrides)
        if not self.supports_json_schema or not _accepts_keyword(create, "response_format"):
            raise StructuredOutputUnsupported(
                f"{type(self).__name__} does not use response_format json_schema"
            )
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "result", "schema": schema, "strict": True},
        }
        return self._send(create, kwargs)

    def _finish(self, response: Any) -> str:
        """Check the finish reason, record usage, and return the text."""
        usage = getattr(response, "usage", None)
        if usage is not None:
            self._record_usage(
                getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0)
            )
        choice = response.choices[0]
        finish = getattr(choice, "finish_reason", None)
        message = choice.message
        content = getattr(message, "content", None)
        refusal = getattr(message, "refusal", None)
        if isinstance(refusal, str) and refusal:
            raise self._response_error(
                RefusedResponseError,
                f"declined to answer (finish_reason={finish})",
                stop_reason=finish,
                partial_text=refusal,
            )
        if finish == "content_filter":
            raise self._response_error(
                RefusedResponseError,
                "output was withheld by the content filter (finish_reason=content_filter)",
                stop_reason=finish,
                partial_text=content if isinstance(content, str) else "",
            )
        if finish == "length":
            raise self._response_error(
                TruncatedResponseError,
                "stopped at its token limit (finish_reason=length) before finishing; "
                "raise max_tokens",
                stop_reason=finish,
                partial_text=content if isinstance(content, str) else "",
            )
        if content is None or (isinstance(content, str) and not content.strip()):
            # Blank is empty too: "" graded by a judge is a non-answer scored
            # as an answer.
            raise self._response_error(
                EmptyResponseError, f"returned no text (finish_reason={finish})", stop_reason=finish
            )
        return content if isinstance(content, str) else str(content)

    # -- tool calling ----------------------------------------------------------

    def respond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        """One Chat Completions turn with function tools (see :meth:`ModelProvider.respond`).

        Tool results go back as ``role: "tool"`` messages. A ``refusal`` on
        the message, or ``finish_reason="content_filter"``, is a ``refusal``
        stop.
        """
        create = self._get_client().chat.completions.create
        kwargs, model = self._respond_request(create, messages, tools, system, settings)
        response = self._call_remembering(
            create, kwargs, token_keys=("max_completion_tokens", "max_tokens")
        )
        return self._parse_response(response, model)

    async def arespond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        client = self._get_async_client()
        if client is None:
            return await super().arespond(messages, tools=tools, system=system, **settings)
        acreate = client.chat.completions.create
        kwargs, model = self._respond_request(acreate, messages, tools, system, settings)
        response = await self._acall_remembering(
            acreate, kwargs, token_keys=("max_completion_tokens", "max_tokens")
        )
        return self._parse_response(response, model)

    def tunable_settings(self) -> list[SettingSpec]:
        """``temperature``, unless the model rejects sampling parameters."""
        if self._sampling_rejected or _model_rejects_sampling(self.model):
            return []
        return [SettingSpec("temperature", bounds=(0.0, min(1.0, self.max_temperature)))]

    def _respond_request(
        self,
        create: Any,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        system: str | None,
        settings: Mapping[str, Any],
    ) -> tuple[dict[str, Any], str]:
        rest = dict(settings)
        model = rest.pop("model", None) or self.model
        max_tokens = rest.pop("max_tokens", None)
        sampling: dict[str, Any] = {
            key: rest.pop(key) for key in ("temperature", "top_p") if key in rest
        }
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": _openai_messages(messages, self.system if system is None else system),
            self._token_key(create): self.max_tokens if max_tokens is None else max_tokens,
            **self._sampling(sampling, create, model=model),
        }
        if tools:
            kwargs["tools"] = [_openai_tool(spec) for spec in tools]
        _pass_through(create, rest, kwargs)
        return kwargs, model

    def _parse_response(self, response: Any, model: str) -> ModelResponse:
        """A Chat Completions response as a :class:`ModelResponse`, its usage recorded."""
        usage = getattr(response, "usage", None)
        recorded = None
        if usage is not None:
            recorded = self._record_usage(
                getattr(usage, "prompt_tokens", 0),
                getattr(usage, "completion_tokens", 0),
                model=model,
            )
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise self._response_error(ProviderResponseError, "returned no choices", usage=recorded)
        choice = choices[0]
        finish = getattr(choice, "finish_reason", None)
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        refusal = getattr(message, "refusal", None)
        blocks: list[Any] = []
        if isinstance(content, str) and content:
            blocks.append(TextBlock(content))
        elif isinstance(refusal, str) and refusal:
            blocks.append(TextBlock(refusal))
        for call in getattr(message, "tool_calls", None) or ():
            function = getattr(call, "function", None) or getattr(call, "custom", None)
            raw = getattr(function, "arguments", None)
            if raw is None:
                raw = getattr(function, "input", None)
            blocks.append(
                ToolUseBlock(
                    id=str(getattr(call, "id", "")),
                    name=str(getattr(function, "name", "")),
                    arguments=parse_arguments(raw),
                    raw=raw if isinstance(raw, str) else None,
                )
            )
        has_calls = any(isinstance(block, ToolUseBlock) for block in blocks)
        if isinstance(refusal, str) and refusal:
            reason = "refusal"
        elif has_calls and finish in (None, "stop"):
            # Some OpenAI-compatible gateways report "stop" with tool calls.
            reason = "tool_use"
        elif finish is None:
            reason = "end_turn"
        else:
            known = _OPENAI_FINISH_REASONS.get(finish) if isinstance(finish, str) else None
            if known is None:
                raise self._response_error(
                    ProviderResponseError,
                    f"stopped for a reason this version does not know (finish_reason={finish!r})",
                    stop_reason=finish,
                    partial_text=content if isinstance(content, str) else "",
                    usage=recorded,
                )
            reason = known
        answered = getattr(response, "model", None)
        return ModelResponse(
            tuple(blocks),
            reason,
            usage=recorded,
            model=answered if isinstance(answered, str) and answered else model,
            provider="openai",
        )


class AzureOpenAIProvider(OpenAIProvider):
    """Azure OpenAI provider (uses ``openai.AzureOpenAI``, imported lazily).

    ``model`` is the Azure *deployment* name. Endpoint/version come from
    arguments or ``AZURE_OPENAI_ENDPOINT`` / ``OPENAI_API_VERSION``.

    There is no built-in default ``api_version``: the SDK ships none and a
    hard-coded date goes stale silently. Without one the SDK raises a clear
    error naming ``OPENAI_API_VERSION`` when the client is first built.
    """

    name = "azure_openai"
    api_key_env = "AZURE_OPENAI_API_KEY"
    #: Depends on the deployment's model and api_version; not assumed.
    supports_json_schema = False

    def __init__(
        self,
        model: str | None = AZURE_OPENAI_DEFAULT_DEPLOYMENT,
        *,
        api_key: str | None = None,
        azure_endpoint: str | None = None,
        api_version: str | None = None,
        client: Any = None,
        **kw: Any,
    ):
        model = _require_model(
            self.name,
            model or os.environ.get("AZURE_OPENAI_DEPLOYMENT"),
            "pass your Azure deployment name as model=, or set AZURE_OPENAI_DEPLOYMENT",
        )
        super().__init__(model, api_key=api_key, client=client, **kw)
        self._azure_endpoint = azure_endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT")
        self._api_version = api_version or os.environ.get("OPENAI_API_VERSION")

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import openai  # lazy
            except ImportError as exc:  # pragma: no cover
                raise ImportError("AzureOpenAIProvider requires 'openai'") from exc
            kwargs: dict[str, Any] = {
                "api_key": self._api_key,
                "api_version": self._api_version,
                **self._client_kwargs(),
            }
            if self._azure_endpoint:
                kwargs["azure_endpoint"] = self._azure_endpoint
            self._client = openai.AzureOpenAI(**kwargs)
        return self._client

    def _build_async_client(self) -> Any:
        import openai  # lazy

        kwargs: dict[str, Any] = {
            "api_key": self._api_key,
            "api_version": self._api_version,
            **self._client_kwargs(),
        }
        if self._azure_endpoint:
            kwargs["azure_endpoint"] = self._azure_endpoint
        return openai.AsyncAzureOpenAI(**kwargs)


class _OpenAICompatibleProvider(OpenAIProvider):
    """An OpenAI-compatible gateway: documented request shape only.

    Gateways document ``max_tokens`` and a 1024-token default was their
    long-standing behaviour here; structured output is not assumed.
    """

    token_limit_param = "max_tokens"
    supports_json_schema = False
    default_max_tokens = 1024


class GroqProvider(_OpenAICompatibleProvider):
    """Groq (OpenAI-compatible API), SDK imported lazily."""

    name = "groq"
    api_key_env = "GROQ_API_KEY"
    default_base_url = "https://api.groq.com/openai/v1"

    def __init__(self, model: str | None = GROQ_DEFAULT_MODEL, **kw: Any):
        hint = "pass a model id from Groq's current model list as model="
        super().__init__(_require_model(self.name, model, hint), **kw)


class TogetherProvider(_OpenAICompatibleProvider):
    """Together AI (OpenAI-compatible API), SDK imported lazily."""

    name = "together"
    api_key_env = "TOGETHER_API_KEY"
    default_base_url = "https://api.together.xyz/v1"

    def __init__(self, model: str | None = TOGETHER_DEFAULT_MODEL, **kw: Any):
        hint = "pass a model id from Together's current serverless list as model="
        super().__init__(_require_model(self.name, model, hint), **kw)


class OpenRouterProvider(_OpenAICompatibleProvider):
    """OpenRouter (OpenAI-compatible API), SDK imported lazily."""

    name = "openrouter"
    api_key_env = "OPENROUTER_API_KEY"
    default_base_url = "https://openrouter.ai/api/v1"

    def __init__(self, model: str | None = OPENROUTER_DEFAULT_MODEL, **kw: Any):
        hint = "pass an OpenRouter model id (vendor/model) as model="
        super().__init__(_require_model(self.name, model, hint), **kw)


class OllamaProvider(_OpenAICompatibleProvider):
    """Local Ollama server via its OpenAI-compatible endpoint.

    Defaults to ``http://localhost:11434/v1`` and a placeholder key (Ollama
    ignores auth). Override ``base_url`` for a remote host.
    """

    name = "ollama"
    api_key_env = "OLLAMA_API_KEY"
    default_base_url = "http://localhost:11434/v1"

    def __init__(
        self, model: str | None = OLLAMA_DEFAULT_MODEL, *, api_key: str | None = None, **kw: Any
    ):
        hint = "pass the name of a model pulled onto the server (see `ollama list`) as model="
        super().__init__(_require_model(self.name, model, hint), api_key=api_key or "ollama", **kw)


class OpenAIResponsesProvider(OpenAIProvider):
    """OpenAI Responses API provider (SDK imported lazily on first call).

    Same client, key and base URL handling as :class:`OpenAIProvider`, which
    keeps Chat Completions for the OpenAI-compatible gateways. Use this one
    for OpenAI's own reasoning models in an agent loop: the Responses API
    returns their reasoning as items that can be sent back, so a model keeps
    its reasoning from one tool call to the next.

    Requests are stateless by default (``store=False``) and ask for
    ``reasoning.encrypted_content``: every output item -- reasoning, messages
    with their ``phase``, function calls -- comes back on the next request
    exactly as it arrived, and nothing has to be kept on OpenAI's side. Pass
    ``store=True`` as a setting to store responses instead. A model that
    refuses encrypted reasoning is asked without it from then on; other models
    still get it.
    """

    name = "openai_responses"

    def __init__(self, model: str = OPENAI_DEFAULT_MODEL, **kw: Any):
        super().__init__(model, **kw)
        #: The models the API refused ``reasoning.encrypted_content`` for.
        self._no_encrypted_reasoning: set[str] = set()

    # -- completion, through the same endpoint ---------------------------------

    def complete(self, prompt: str, **overrides: Any) -> str:
        messages, kwargs = self._prompt(prompt, overrides)
        return self._text(self.respond(messages, **kwargs))

    async def acomplete(self, prompt: str, **overrides: Any) -> str:
        messages, kwargs = self._prompt(prompt, overrides)
        return self._text(await self.arespond(messages, **kwargs))

    def complete_json(self, prompt: str, schema: dict[str, Any], **overrides: Any) -> str:
        messages, kwargs = self._prompt(prompt, overrides)
        kwargs["text"] = {
            "format": {"type": "json_schema", "name": "result", "schema": schema, "strict": True}
        }
        return self._text(self.respond(messages, **kwargs))

    def _prompt(
        self, prompt: str, overrides: Mapping[str, Any]
    ) -> tuple[list[Message], dict[str, Any]]:
        """The prompt as a conversation, and the settings to send it with: every
        override goes on to :meth:`respond` (``model``, ``effort``, ``store``...),
        which falls back to the provider's own system prompt, token limit and
        temperature where none is given."""
        return [Message.user(prompt)], dict(overrides)

    def _text(self, response: ModelResponse) -> str:
        """The text of a completion, or the typed error its stop reason calls for."""
        text = response.text
        if response.stop_reason == "refusal":
            raise self._response_error(
                RefusedResponseError, "declined to answer", stop_reason="refusal", partial_text=text
            )
        if response.stop_reason in ("max_tokens", "context_window_exceeded"):
            raise self._response_error(
                TruncatedResponseError,
                "stopped at its token limit before finishing; raise max_tokens",
                stop_reason=response.stop_reason,
                partial_text=text,
            )
        if not text.strip():
            raise self._response_error(
                EmptyResponseError, "returned no text", stop_reason=response.stop_reason
            )
        return text

    # -- tool calling ----------------------------------------------------------

    def respond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        """One Responses API turn with function tools (see :meth:`ModelProvider.respond`).

        Tool results go back as ``function_call_output`` items. ``effort`` is
        sent as ``reasoning.effort``. A ``refusal`` in the output, or a
        response cut short by the content filter, is a ``refusal`` stop; a
        failed response raises :class:`ProviderResponseError`.
        """
        create = self._get_client().responses.create
        kwargs, model = self._respond_request(create, messages, tools, system, settings)
        try:
            response = self._call_remembering(create, kwargs)
        except Exception as exc:  # noqa: BLE001 - re-raised unless it is the include
            if not self._drop_encrypted(kwargs, exc):
                raise
            response = self._call_remembering(create, kwargs)
        return self._parse_response(response, model)

    async def arespond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        client = self._get_async_client()
        if client is None:
            return await asyncio.to_thread(
                self.respond, messages, tools=tools, system=system, **settings
            )
        acreate = client.responses.create
        kwargs, model = self._respond_request(acreate, messages, tools, system, settings)
        try:
            response = await self._acall_remembering(acreate, kwargs)
        except Exception as exc:  # noqa: BLE001 - re-raised unless it is the include
            if not self._drop_encrypted(kwargs, exc):
                raise
            response = await self._acall_remembering(acreate, kwargs)
        return self._parse_response(response, model)

    def tunable_settings(self) -> list[SettingSpec]:
        """``effort`` for OpenAI's reasoning models, at the levels every one of
        them takes; ``temperature`` for the others."""
        if _openai_reasoning_model(self.model):
            return [SettingSpec("effort", candidates=("low", "medium", "high"))]
        return super().tunable_settings()

    def _drop_encrypted(self, kwargs: dict[str, Any], exc: Exception) -> bool:
        """Whether ``exc`` refused encrypted reasoning; if so, ask that model
        without it from now on."""
        include = kwargs.get("include")
        if not (isinstance(include, list) and _ENCRYPTED_REASONING in include):
            return False
        text = str(exc).lower()
        if _rejected_param(exc) != "include" and "encrypted_content" not in text:
            return False
        self._no_encrypted_reasoning.add(kwargs["model"])
        remaining = [item for item in include if item != _ENCRYPTED_REASONING]
        if remaining:
            kwargs["include"] = remaining
        else:
            kwargs.pop("include")
        return True

    def _respond_request(
        self,
        create: Any,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        system: str | None,
        settings: Mapping[str, Any],
    ) -> tuple[dict[str, Any], str]:
        rest = dict(settings)
        model = rest.pop("model", None) or self.model
        max_tokens = rest.pop("max_tokens", None)
        effort = rest.pop("effort", None)
        sampling: dict[str, Any] = {
            key: rest.pop(key) for key in ("temperature", "top_p") if key in rest
        }
        kwargs: dict[str, Any] = {
            "model": model,
            "input": _responses_input(messages),
            "max_output_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "store": bool(rest.pop("store", False)),
            **self._sampling(sampling, create, model=model),
        }
        system = self.system if system is None else system
        if system:
            kwargs["instructions"] = system
        if tools:
            kwargs["tools"] = [_responses_tool(spec) for spec in tools]
        if effort is not None:
            reasoning = rest.pop("reasoning", None)
            rest["reasoning"] = {
                **(dict(reasoning) if isinstance(reasoning, Mapping) else {}),
                "effort": effort,
            }
        include = list(rest.pop("include", None) or ())
        if (
            not kwargs["store"]
            and model not in self._no_encrypted_reasoning
            and _ENCRYPTED_REASONING not in include
        ):
            include.append(_ENCRYPTED_REASONING)
        if include:
            kwargs["include"] = include
        _pass_through(create, rest, kwargs)
        return kwargs, model

    def _parse_response(self, response: Any, model: str) -> ModelResponse:
        """A Responses API response as a :class:`ModelResponse`, its usage recorded."""
        usage = getattr(response, "usage", None)
        recorded = None
        if usage is not None:
            # output_tokens already includes the reasoning tokens.
            recorded = self._record_usage(
                getattr(usage, "input_tokens", 0), getattr(usage, "output_tokens", 0), model=model
            )
        blocks: list[Any] = []
        refused = False
        for item in getattr(response, "output", None) or ():
            payload = _openai_item_json(item)
            kind = payload.get("type")
            if kind == "message":
                parts = payload.get("content") or []
                texts = [p.get("text", "") for p in parts if p.get("type") == "output_text"]
                refusals = [p.get("refusal", "") for p in parts if p.get("type") == "refusal"]
                refused = refused or bool(refusals)
                blocks.append(TextBlock("".join(texts) or "".join(refusals), raw=payload))
            elif kind == "function_call":
                raw = payload.get("arguments")
                blocks.append(
                    ToolUseBlock(
                        id=str(payload.get("call_id", "")),
                        name=str(payload.get("name", "")),
                        arguments=parse_arguments(raw),
                        raw=payload,
                    )
                )
            else:
                # Reasoning and anything newer: kept, sent back, never shown.
                blocks.append(RawBlock("openai_responses", payload))
        text = "".join(b.text for b in blocks if isinstance(b, TextBlock))
        status = getattr(response, "status", None)
        details = getattr(response, "incomplete_details", None)
        cut = getattr(details, "reason", None)
        if status in (None, "completed"):
            if refused:
                reason = "refusal"
            elif any(isinstance(block, ToolUseBlock) for block in blocks):
                reason = "tool_use"
            else:
                reason = "end_turn"
        elif status == "incomplete" and cut in _RESPONSES_INCOMPLETE:
            reason = _RESPONSES_INCOMPLETE[cut]
        elif status == "failed":
            error = getattr(response, "error", None)
            detail = getattr(error, "message", None) or getattr(error, "code", None) or "no detail"
            raise self._response_error(
                ProviderResponseError,
                f"failed ({detail})",
                stop_reason=status,
                partial_text=text,
                usage=recorded,
            )
        else:
            label = f"{status}, {cut}" if cut else str(status)
            raise self._response_error(
                ProviderResponseError,
                f"returned a response this version does not handle (status={label})",
                stop_reason=status,
                partial_text=text,
                usage=recorded,
            )
        answered = getattr(response, "model", None)
        return ModelResponse(
            tuple(blocks),
            reason,
            usage=recorded,
            model=answered if isinstance(answered, str) and answered else model,
            provider="openai_responses",
        )


#: What ``include`` asks for so reasoning can be sent back without storing it.
_ENCRYPTED_REASONING = "reasoning.encrypted_content"

#: Responses API ``incomplete_details.reason`` values, normalised.
_RESPONSES_INCOMPLETE: dict[str, str] = {
    "max_output_tokens": "max_tokens",
    "reasoning_deadline_exceeded": "max_tokens",
    "content_filter": "refusal",
}


#: Gemini finish reasons meaning the vendor withheld or blocked the output.
_GEMINI_BLOCKED = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
        "LANGUAGE",
        "MODEL_ARMOR",
    }
)


def _enum_name(value: Any) -> str | None:
    if value is None:
        return None
    name = getattr(value, "value", value)
    return name if isinstance(name, str) else str(name)


def _legacy_enum_name(value: Any) -> str | None:
    """Name of a ``google.generativeai`` proto enum (``.name``), else ``str``."""
    if value is None:
        return None
    name = getattr(value, "name", None)
    return name if isinstance(name, str) else str(value)


class GeminiProvider(ModelProvider):
    """Google Gemini provider (uses the ``google-genai`` SDK, imported lazily).

    Falls back to the legacy ``google-generativeai`` package if ``google-genai``
    is unavailable. API key from argument or ``GEMINI_API_KEY`` /
    ``GOOGLE_API_KEY``.

    The system text travels in ``config.system_instruction``, never
    concatenated into ``contents``: the judge relies on the system/data split
    to keep grading instructions apart from the untrusted text being graded.
    (The legacy package, which is not maintained, keeps its old behaviour.)
    google-genai does not retry unless ``http_options.retry_options`` is set,
    so no retry layer stacks under the library's own.

    Two defaults differ from the other providers, both on Google's guidance:

    * ``temperature`` defaults to ``None`` -- nothing is sent and the model
      uses its own default. Google "strongly recommends" leaving Gemini 3
      models at ``1.0`` and warns that lower values can cause looping or
      degraded reasoning. Pass ``temperature=`` explicitly to override.
    * ``max_tokens`` defaults to 32768, because thinking tokens count against
      ``max_output_tokens``; the old 1024 was spent thinking and every reply
      came back ``MAX_TOKENS``.
    """

    name = "gemini"
    #: Thinking counts toward ``max_output_tokens``; Google's guidance for an
    #: existing app with a lower limit is to raise it to 32,768.
    default_max_tokens = 32768

    def __init__(
        self,
        model: str = GEMINI_DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        client: Any = None,
        **kw: Any,
    ):
        kw.setdefault("temperature", None)
        super().__init__(model, **kw)
        self._api_key = (
            api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        )
        self._client = client
        self._legacy = False

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from google import genai  # lazy, modern SDK

                client_kwargs: dict[str, Any] = {"api_key": self._api_key}
                if self.timeout is not None:
                    # google-genai takes its timeout in milliseconds.
                    client_kwargs["http_options"] = {"timeout": int(self.timeout * 1000)}
                self._client = genai.Client(**client_kwargs)
            except ImportError:
                try:
                    import google.generativeai as genai_legacy  # lazy, legacy SDK
                except ImportError as exc:  # pragma: no cover
                    raise ImportError(
                        "GeminiProvider requires 'google-genai' (or 'google-generativeai')"
                    ) from exc
                genai_legacy.configure(api_key=self._api_key)
                self._client = genai_legacy
                self._legacy = True
        return self._client

    def _config(self, overrides: dict[str, Any]) -> dict[str, Any]:
        cfg = self._resolved(overrides)
        sampling = self._sampling(overrides)
        config: dict[str, Any] = {"max_output_tokens": cfg["max_tokens"]}
        if cfg["system"]:
            config["system_instruction"] = cfg["system"]
        if "temperature" in sampling:
            config["temperature"] = sampling["temperature"]
        if "top_p" in sampling:
            config["top_p"] = sampling["top_p"]
        return config

    def complete(self, prompt: str, **overrides: Any) -> str:
        client = self._get_client()
        if self._legacy:
            return self._complete_legacy(client, prompt, overrides)
        return self._generate(client, prompt, self._config(overrides))

    def _complete_legacy(self, client: Any, prompt: str, overrides: dict[str, Any]) -> str:
        """The unmaintained ``google.generativeai`` path.

        Sends the token limit and sampling parameters, keeps the system text
        out of the prompt where the package's ``GenerativeModel`` accepts
        ``system_instruction``, and reads the block / finish reason instead of
        returning ``""`` for a blocked or truncated reply.
        """
        cfg = self._resolved(overrides)
        sampling = self._sampling(overrides)
        generation_config: dict[str, Any] = {"max_output_tokens": cfg["max_tokens"], **sampling}
        model_cls = client.GenerativeModel
        full_prompt = prompt
        if cfg["system"] and _accepts_keyword(model_cls, "system_instruction"):
            model = model_cls(self.model, system_instruction=cfg["system"])
        else:
            model = model_cls(self.model)
            if cfg["system"]:
                full_prompt = f"{cfg['system']}\n\n{prompt}"
        generate = model.generate_content
        call_kwargs: dict[str, Any] = {}
        if _accepts_keyword(generate, "generation_config"):
            call_kwargs["generation_config"] = generation_config
        if self.timeout is not None and _accepts_keyword(generate, "request_options"):
            call_kwargs["request_options"] = {"timeout": self.timeout}
        response = generate(full_prompt, **call_kwargs)
        feedback = getattr(response, "prompt_feedback", None)
        blocked = _legacy_enum_name(getattr(feedback, "block_reason", None))
        if blocked and blocked not in ("BLOCK_REASON_UNSPECIFIED", "0"):
            raise self._response_error(
                RefusedResponseError,
                f"blocked the prompt (block_reason={blocked})",
                stop_reason=blocked,
            )
        candidates = getattr(response, "candidates", None)
        finish = None
        if candidates:
            try:
                finish = _legacy_enum_name(getattr(candidates[0], "finish_reason", None))
            except Exception:  # noqa: BLE001 -- an unindexable container
                finish = None
        try:
            # `.text` raises ValueError when the candidate carries no text part.
            text = response.text
        except Exception:  # noqa: BLE001
            text = ""
        return self._checked_text(
            text,
            finish,
            truncated=("max_tokens", "2"),
            refused=tuple(r.lower() for r in _GEMINI_BLOCKED) + ("3", "4"),
            finished=("stop", "1"),
        )

    def complete_json(self, prompt: str, schema: dict[str, Any], **overrides: Any) -> str:
        client = self._get_client()
        if self._legacy:
            raise StructuredOutputUnsupported("legacy google-generativeai path")
        config = self._config(overrides)
        config["response_mime_type"] = "application/json"
        config["response_json_schema"] = schema
        return self._generate(client, prompt, config)

    def _generate(self, client: Any, prompt: str, config: dict[str, Any]) -> str:
        response = self._call_remembering(
            lambda **kw: client.models.generate_content(model=self.model, **kw),
            {"contents": prompt, "config": config},
        )
        return self._finish(response)

    def _finish(self, response: Any) -> str:
        """Check block / finish reasons, record usage, and return the text."""
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            output = _int(getattr(usage, "candidates_token_count", 0)) + _int(
                getattr(usage, "thoughts_token_count", 0)
            )
            self._record_usage(getattr(usage, "prompt_token_count", 0), output)
        feedback = getattr(response, "prompt_feedback", None)
        blocked = _enum_name(getattr(feedback, "block_reason", None))
        if blocked:
            raise self._response_error(
                RefusedResponseError,
                f"blocked the prompt (block_reason={blocked})",
                stop_reason=blocked,
            )
        candidates = getattr(response, "candidates", None)
        finish = None
        if isinstance(candidates, list) and candidates:
            finish = _enum_name(getattr(candidates[0], "finish_reason", None))
        text = getattr(response, "text", None)
        text = text if isinstance(text, str) else ""
        if finish in _GEMINI_BLOCKED:
            raise self._response_error(
                RefusedResponseError,
                f"withheld its output (finish_reason={finish})",
                stop_reason=finish,
                partial_text=text,
            )
        if finish == "MAX_TOKENS":
            raise self._response_error(
                TruncatedResponseError,
                "stopped at its token limit (finish_reason=MAX_TOKENS) before finishing; "
                "raise max_tokens",
                stop_reason=finish,
                partial_text=text,
            )
        if finish is not None and finish != "STOP":
            # Allow-list, not block-list: Gemini keeps adding finish reasons
            # (MALFORMED_FUNCTION_CALL, UNEXPECTED_TOOL_CALL, MALFORMED_RESPONSE,
            # OTHER, ...) and each new one used to pass as a normal answer,
            # partial text and all.
            raise self._response_error(
                ProviderResponseError,
                f"did not finish normally (finish_reason={finish})",
                stop_reason=finish,
                partial_text=text,
            )
        if not text.strip():
            raise self._response_error(
                EmptyResponseError, f"returned no text (finish_reason={finish})", stop_reason=finish
            )
        return text

    # -- tool calling ----------------------------------------------------------

    def respond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        """One ``generate_content`` turn with function declarations (see
        :meth:`ModelProvider.respond`).

        The model's parts go back exactly as they arrived, in order, so the
        thought signatures Gemini 3 attaches to them are kept; function calls
        written by another provider carry none, and Gemini may refuse a turn
        that relies on them. Each result goes back as a ``function_response``
        part with its call's ``id`` and name: ``{"output": ...}``, or
        ``{"error": ...}`` for a failed or refused call.

        ``thinking_level`` is sent as ``thinking_config.thinking_level``, and
        any other ``GenerateContentConfig`` field is sent in the config as
        given. A finish reason that means the call itself went wrong
        (``MALFORMED_FUNCTION_CALL``, ``MISSING_THOUGHT_SIGNATURE``, ...) raises
        :class:`ProviderResponseError`.

        Raises:
            ToolCallingUnsupported: Only the legacy ``google-generativeai``
                package is installed.
        """
        client = self._get_client()
        model, kwargs = self._respond_request(messages, tools, system, settings)
        response = self._call_remembering(
            lambda **kw: client.models.generate_content(model=model, **kw), kwargs
        )
        return self._parse_response(response, model)

    async def arespond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        client = self._get_client()
        aio = getattr(client, "aio", None)
        if aio is None:
            return await super().arespond(messages, tools=tools, system=system, **settings)
        model, kwargs = self._respond_request(messages, tools, system, settings)

        async def _generate(**kw: Any) -> Any:
            return await aio.models.generate_content(model=model, **kw)

        response = await self._acall_remembering(_generate, kwargs)
        return self._parse_response(response, model)

    def tunable_settings(self) -> list[SettingSpec]:
        """``thinking_level`` for Gemini 3 models, ``temperature`` for older ones.

        Not ``temperature`` on Gemini 3: Google recommends leaving it at its
        default there, and warns that lower values can degrade reasoning.
        """
        if _is_gemini_3(self.model):
            return [SettingSpec("thinking_level", candidates=("low", "high"))]
        if self._sampling_rejected:
            return []
        return [SettingSpec("temperature", bounds=(0.0, 1.0))]

    def _respond_request(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        system: str | None,
        settings: Mapping[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        if self._legacy:
            raise ToolCallingUnsupported(
                "GeminiProvider has tool calling only through the 'google-genai' package; "
                "the legacy 'google-generativeai' package is installed"
            )
        rest = dict(settings)
        model = rest.pop("model", None) or self.model
        max_tokens = rest.pop("max_tokens", None)
        thinking_level = rest.pop("thinking_level", None)
        given = rest.pop("config", None)
        sampling: dict[str, Any] = {
            key: rest.pop(key) for key in ("temperature", "top_p") if key in rest
        }
        config: dict[str, Any] = dict(given) if isinstance(given, Mapping) else {}
        config["max_output_tokens"] = self.max_tokens if max_tokens is None else max_tokens
        config.update(self._sampling(sampling, model=model))
        system = self.system if system is None else system
        if system:
            config["system_instruction"] = system
        if tools:
            config["tools"] = [{"function_declarations": [_gemini_tool(spec) for spec in tools]}]
        if thinking_level is not None:
            thinking = config.get("thinking_config")
            config["thinking_config"] = {
                **(dict(thinking) if isinstance(thinking, Mapping) else {}),
                "thinking_level": thinking_level,
            }
        known = _gemini_config_fields()
        unknown = sorted(key for key in rest if known is not None and key not in known)
        if unknown:
            raise ValueError(
                f"GeminiProvider.respond got settings that are not GenerateContentConfig "
                f"fields: {', '.join(unknown)}"
            )
        config.update(rest)
        return model, {"contents": _gemini_contents(messages), "config": config}

    def _parse_response(self, response: Any, model: str) -> ModelResponse:
        """A ``generate_content`` response as a :class:`ModelResponse`, its usage recorded."""
        usage = getattr(response, "usage_metadata", None)
        recorded = None
        if usage is not None:
            # Tool results sent back count as input; thinking counts as output.
            recorded = self._record_usage(
                _int(getattr(usage, "prompt_token_count", 0))
                + _int(getattr(usage, "tool_use_prompt_token_count", 0)),
                _int(getattr(usage, "candidates_token_count", 0))
                + _int(getattr(usage, "thoughts_token_count", 0)),
                model=model,
            )
        answered = getattr(response, "model_version", None)
        answered = answered if isinstance(answered, str) and answered else model
        feedback = getattr(response, "prompt_feedback", None)
        blocked = _enum_name(getattr(feedback, "block_reason", None))
        if blocked and blocked != "BLOCKED_REASON_UNSPECIFIED":
            # The prompt itself was refused: no candidate was written.
            return ModelResponse((), "refusal", usage=recorded, model=answered, provider="gemini")
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            raise self._response_error(
                ProviderResponseError, "returned no candidates", usage=recorded
            )
        candidate = candidates[0]
        content = getattr(candidate, "content", None)
        blocks: list[Any] = []
        for part in getattr(content, "parts", None) or ():
            payload = _gemini_part_json(part)
            call = payload.get("function_call")
            if isinstance(call, Mapping):
                call_id = call.get("id")
                blocks.append(
                    ToolUseBlock(
                        # Not every backend numbers its calls; the harness needs an id.
                        id=str(call_id) if call_id else f"gemini_call_{uuid.uuid4().hex[:16]}",
                        name=str(call.get("name", "")),
                        arguments=parse_arguments(call.get("args")),
                        raw=payload,
                    )
                )
            elif isinstance(payload.get("text"), str) and not payload.get("thought"):
                blocks.append(TextBlock(payload["text"], raw=payload))
            else:
                # Thoughts, bare signatures, code execution: kept, never shown.
                blocks.append(RawBlock("gemini", payload))
        finish = _enum_name(getattr(candidate, "finish_reason", None))
        has_calls = any(isinstance(block, ToolUseBlock) for block in blocks)
        if finish in (None, "STOP", "FINISH_REASON_UNSPECIFIED"):
            reason = "tool_use" if has_calls else "end_turn"
        elif finish == "MAX_TOKENS":
            reason = "max_tokens"
        elif finish in _GEMINI_BLOCKED:
            reason = "refusal"
        else:
            raise self._response_error(
                ProviderResponseError,
                f"did not finish normally (finish_reason={finish})",
                stop_reason=finish,
                partial_text="".join(b.text for b in blocks if isinstance(b, TextBlock)),
                usage=recorded,
            )
        return ModelResponse(
            tuple(blocks), reason, usage=recorded, model=answered, provider="gemini"
        )


class MistralProvider(ModelProvider):
    """Mistral provider (uses the ``mistralai`` SDK, imported lazily).

    :meth:`complete` reads the response's ``finish_reason``: ``length`` /
    ``model_length`` raise :class:`TruncatedResponseError`, ``error`` raises
    :class:`ProviderResponseError`, and blank text raises
    :class:`EmptyResponseError`. :meth:`respond` sends the same chat request
    with function tools, so this provider can drive an agent.
    """

    name = "mistral"

    def __init__(
        self,
        model: str = MISTRAL_DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        client: Any = None,
        **kw: Any,
    ):
        super().__init__(model, **kw)
        self._api_key = api_key or os.environ.get("MISTRAL_API_KEY")
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            if not self._api_key:
                # The SDK builds a client without a key and fails on the first
                # request; say so before a run starts.
                raise ValueError(
                    "The 'mistral' provider needs an API key: set MISTRAL_API_KEY or pass api_key=."
                )
            # mistralai 2.x moved the client to ``mistralai.client``; 1.x has
            # it at the top level.
            try:
                module = importlib.import_module("mistralai.client")
                mistral_cls = module.Mistral
            except (ImportError, AttributeError):
                try:
                    mistral_cls = importlib.import_module("mistralai").Mistral
                except (ImportError, AttributeError) as exc:
                    raise ImportError(
                        "MistralProvider requires 'mistralai' (pip install mistralai)"
                    ) from exc
            client_kwargs: dict[str, Any] = {"api_key": self._api_key}
            if self.timeout is not None:
                client_kwargs["timeout_ms"] = int(self.timeout * 1000)  # the SDK takes ms
            self._client = mistral_cls(**client_kwargs)
        return self._client

    def complete(self, prompt: str, **overrides: Any) -> str:
        cfg = self._resolved(overrides)
        sampling = self._sampling(overrides)
        client = self._get_client()
        messages = []
        if cfg["system"]:
            messages.append({"role": "system", "content": cfg["system"]})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": cfg["max_tokens"],
            **sampling,
        }
        response = self._call_remembering(client.chat.complete, kwargs)
        usage = getattr(response, "usage", None)
        if usage is not None:
            self._record_usage(
                getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0)
            )
        choice = response.choices[0]
        content = getattr(choice.message, "content", None)
        # A reasoning model returns a list of chunks; only the text ones are the answer.
        text = _join_text_blocks(content) if isinstance(content, list) else content
        return self._checked_text(
            text,
            getattr(choice, "finish_reason", None),
            truncated=("length", "model_length"),
            refused=("content_filter",),
            failed=("error",),
        )

    # -- tool calling ----------------------------------------------------------

    def respond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        """One chat completion with function tools (see :meth:`ModelProvider.respond`).

        Tool results go back as ``role: "tool"`` messages that name their
        call. Mistral's reasoning (``thinking`` chunks, signatures included)
        goes back to Mistral exactly as it arrived. ``effort`` is sent as
        ``reasoning_effort``. The SDK has no way to send a field it does not
        know, so a setting ``chat.complete`` does not take raises
        ``ValueError`` before any request is made.

        Mistral writes tool-call ids of nine letters and digits, and its API
        has been known to refuse ids of any other form. So any other id in the
        conversation (one another provider wrote, say) is replaced in the
        request by one of that form, derived from the original, so a call and
        its result still match.
        """
        create = self._get_client().chat.complete
        kwargs, model = self._respond_request(create, messages, tools, system, settings)
        return self._parse_response(self._call_remembering(create, kwargs), model)

    async def arespond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        """Async twin of :meth:`respond`, through ``chat.complete_async``.

        A client without it (a stand-in) is called on a worker thread instead.
        """
        acreate = getattr(getattr(self._get_client(), "chat", None), "complete_async", None)
        if acreate is None:
            return await super().arespond(messages, tools=tools, system=system, **settings)
        kwargs, model = self._respond_request(acreate, messages, tools, system, settings)
        response = await self._acall_remembering(acreate, kwargs)
        return self._parse_response(response, model)

    def tunable_settings(self) -> list[SettingSpec]:
        """``temperature``, unless the API has rejected sampling parameters.

        Not ``effort``: which Mistral models take ``reasoning_effort`` is not
        something this module knows, and a guess would fail every call.
        """
        if self._sampling_rejected or _model_rejects_sampling(self.model):
            return []
        return [SettingSpec("temperature", bounds=(0.0, min(1.0, self.max_temperature)))]

    def _respond_request(
        self,
        create: Any,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        system: str | None,
        settings: Mapping[str, Any],
    ) -> tuple[dict[str, Any], str]:
        rest = dict(settings)
        model = rest.pop("model", None) or self.model
        max_tokens = rest.pop("max_tokens", None)
        effort = rest.pop("effort", None)
        sampling: dict[str, Any] = {
            key: rest.pop(key) for key in ("temperature", "top_p") if key in rest
        }
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": _mistral_messages(messages, self.system if system is None else system),
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            **self._sampling(sampling, create, model=model),
        }
        if tools:
            # Mistral's function tools have the Chat Completions shape.
            kwargs["tools"] = [_openai_tool(spec) for spec in tools]
        if effort is not None:
            rest["reasoning_effort"] = effort
        unknown = sorted(key for key in rest if not _accepts_keyword(create, key))
        if unknown:
            raise ValueError(
                "MistralProvider.respond got settings that the mistralai SDK's chat.complete "
                f"does not take: {', '.join(unknown)}"
            )
        kwargs.update(rest)
        return kwargs, model

    def _parse_response(self, response: Any, model: str) -> ModelResponse:
        """A chat completion as a :class:`ModelResponse`, its usage recorded."""
        usage = getattr(response, "usage", None)
        recorded = None
        if usage is not None:
            recorded = self._record_usage(
                getattr(usage, "prompt_tokens", 0),
                getattr(usage, "completion_tokens", 0),
                model=model,
            )
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise self._response_error(ProviderResponseError, "returned no choices", usage=recorded)
        choice = choices[0]
        finish = getattr(choice, "finish_reason", None)
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        blocks: list[Any] = []
        if isinstance(content, str):
            if content:
                blocks.append(TextBlock(content))
        else:
            for chunk in content or ():
                payload = _mistral_chunk_json(chunk)
                if payload.get("type") == "text" and isinstance(payload.get("text"), str):
                    blocks.append(TextBlock(payload["text"], raw=payload))
                else:
                    # Reasoning and anything newer: kept, sent back, never shown.
                    blocks.append(RawBlock("mistral", payload))
        for call in getattr(message, "tool_calls", None) or ():
            function = getattr(call, "function", None)
            raw = getattr(function, "arguments", None)
            call_id = getattr(call, "id", None)
            blocks.append(
                ToolUseBlock(
                    # A call always has an id here; one Mistral would accept.
                    id=call_id if isinstance(call_id, str) and call_id else uuid.uuid4().hex[:9],
                    name=str(getattr(function, "name", "")),
                    arguments=parse_arguments(raw),
                    raw=raw if isinstance(raw, str) else None,
                )
            )
        has_calls = any(isinstance(block, ToolUseBlock) for block in blocks)
        if has_calls and finish in (None, "stop"):
            reason = "tool_use"
        elif finish is None:
            reason = "end_turn"
        else:
            known = _MISTRAL_FINISH_REASONS.get(finish) if isinstance(finish, str) else None
            if known is None:
                # ``error`` among them: the generation itself went wrong.
                raise self._response_error(
                    ProviderResponseError,
                    f"did not finish normally (finish_reason={finish!r})",
                    stop_reason=finish,
                    partial_text="".join(b.text for b in blocks if isinstance(b, TextBlock)),
                    usage=recorded,
                )
            reason = known
        answered = getattr(response, "model", None)
        return ModelResponse(
            tuple(blocks),
            reason,
            usage=recorded,
            model=answered if isinstance(answered, str) and answered else model,
            provider="mistral",
        )


class CohereProvider(ModelProvider):
    """Cohere provider (uses the ``cohere`` SDK v2, imported lazily).

    :meth:`complete` sends ``max_tokens`` and reads the response's
    ``finish_reason``: ``MAX_TOKENS`` raises :class:`TruncatedResponseError`,
    ``ERROR`` / ``TIMEOUT`` raise :class:`ProviderResponseError`, and blank
    text raises :class:`EmptyResponseError`. :meth:`respond` sends the same
    chat request with function tools, so this provider can drive an agent.

    Args:
        async_client: A pre-built ``cohere.AsyncClientV2`` for
            :meth:`arespond`. Without one it is built like the sync client,
            unless a sync ``client`` was injected, in which case
            :meth:`arespond` calls that one on a worker thread.
        sdk_max_retries: Retry count for the SDK's own retry layer (default
            ``0``, so it does not stack under the library's
            :class:`~adapt_agent.optimization.retry.RetryPolicy`). ``None``
            keeps the SDK default (2).
    """

    name = "cohere"
    max_temperature = 1.0

    def __init__(
        self,
        model: str = COHERE_DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        client: Any = None,
        async_client: Any = None,
        **kw: Any,
    ):
        self._sdk_max_retries = kw.pop("sdk_max_retries", 0)
        super().__init__(model, **kw)
        self._api_key = api_key or os.environ.get("COHERE_API_KEY")
        self._client = client
        self._client_injected = client is not None
        self._async_client = async_client

    def _client_kwargs(self) -> dict[str, Any]:
        client_kwargs: dict[str, Any] = {"api_key": self._api_key}
        if self.timeout is not None:
            client_kwargs["timeout"] = self.timeout
        if self._sdk_max_retries is not None:
            client_kwargs["max_retries"] = self._sdk_max_retries
        return client_kwargs

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import cohere  # lazy
            except ImportError as exc:  # pragma: no cover
                raise ImportError("CohereProvider requires 'cohere'") from exc
            self._client = cohere.ClientV2(**self._client_kwargs())
        return self._client

    def _get_async_client(self) -> Any:
        """The SDK's async client, or ``None`` when one cannot be derived."""
        if self._async_client is None and not self._client_injected:
            import cohere  # lazy

            self._async_client = cohere.AsyncClientV2(**self._client_kwargs())
        return self._async_client

    def complete(self, prompt: str, **overrides: Any) -> str:
        cfg = self._resolved(overrides)
        sampling = self._sampling(overrides)
        client = self._get_client()
        messages = []
        if cfg["system"]:
            messages.append({"role": "system", "content": cfg["system"]})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": cfg["max_tokens"],
            **sampling,
        }
        response = self._call_remembering(client.chat, kwargs)
        tokens = getattr(getattr(response, "usage", None), "tokens", None)
        if tokens is not None:
            self._record_usage(
                getattr(tokens, "input_tokens", 0), getattr(tokens, "output_tokens", 0)
            )
        finish = getattr(response, "finish_reason", None)
        return self._checked_text(
            _join_text_blocks(getattr(response.message, "content", "") or ""),
            finish if isinstance(finish, str) else _enum_name(finish),
            truncated=("max_tokens",),
            failed=("error", "timeout"),
        )

    # -- tool calling ----------------------------------------------------------

    def respond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        """One v2 chat turn with function tools (see :meth:`ModelProvider.respond`).

        Tool results go back as ``role: "tool"`` messages. Cohere's reasoning
        (``thinking`` content), its ``tool_plan`` and its citations are kept
        as provider blocks and go back to Cohere exactly as they arrived;
        none of them is shown as the answer. ``top_p`` is sent as Cohere's
        ``p``. Cohere's ``strict_tools`` covers every tool in a request, so it
        is sent only when every tool asks for strict arguments. A setting
        ``chat`` does not take goes in the request body through
        ``request_options``, so it still reaches the API.
        """
        client = self._get_client()
        kwargs, model = self._respond_request(
            _cohere_chat_signature(client), messages, tools, system, settings
        )
        return self._parse_response(self._call_remembering(client.chat, kwargs), model)

    async def arespond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        client = self._get_async_client()
        if client is None:
            return await super().arespond(messages, tools=tools, system=system, **settings)
        kwargs, model = self._respond_request(
            _cohere_chat_signature(client), messages, tools, system, settings
        )
        response = await self._acall_remembering(client.chat, kwargs)
        return self._parse_response(response, model)

    def tunable_settings(self) -> list[SettingSpec]:
        """``temperature``, unless the API has rejected sampling parameters."""
        if self._sampling_rejected or _model_rejects_sampling(self.model):
            return []
        return [SettingSpec("temperature", bounds=(0.0, self.max_temperature))]

    def _respond_request(
        self,
        chat: Any,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        system: str | None,
        settings: Mapping[str, Any],
    ) -> tuple[dict[str, Any], str]:
        """The keywords for ``chat`` (read only for its signature), and the model."""
        rest = dict(settings)
        model = rest.pop("model", None) or self.model
        max_tokens = rest.pop("max_tokens", None)
        sampling: dict[str, Any] = {
            key: rest.pop(key) for key in ("temperature", "top_p") if key in rest
        }
        chosen = self._sampling(sampling, model=model)
        if "top_p" in chosen:
            chosen["p"] = chosen.pop("top_p")
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": _cohere_messages(messages, self.system if system is None else system),
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            **chosen,
        }
        if tools:
            kwargs["tools"] = [_cohere_tool(spec) for spec in tools]
            if all(spec.strict for spec in tools):
                kwargs["strict_tools"] = True
        _cohere_pass_through(chat, rest, kwargs)
        return kwargs, model

    def _parse_response(self, response: Any, model: str) -> ModelResponse:
        """A v2 chat response as a :class:`ModelResponse`, its usage recorded."""
        tokens = getattr(getattr(response, "usage", None), "tokens", None)
        recorded = None
        if tokens is not None:
            recorded = self._record_usage(
                getattr(tokens, "input_tokens", 0), getattr(tokens, "output_tokens", 0), model=model
            )
        message = getattr(response, "message", None)
        blocks: list[Any] = []
        for item in getattr(message, "content", None) or ():
            payload = _block_json(item)
            if payload.get("type") == "text" and isinstance(payload.get("text"), str):
                blocks.append(TextBlock(payload["text"], raw=payload))
            else:
                # Reasoning and anything newer: kept, sent back, never shown.
                blocks.append(RawBlock("cohere", payload))
        plan = getattr(message, "tool_plan", None)
        if isinstance(plan, str) and plan:
            blocks.append(RawBlock("cohere", {"tool_plan": plan}))
        for call in getattr(message, "tool_calls", None) or ():
            function = getattr(call, "function", None)
            raw = getattr(function, "arguments", None)
            call_id = getattr(call, "id", None)
            blocks.append(
                ToolUseBlock(
                    id=(
                        call_id
                        if isinstance(call_id, str) and call_id
                        else f"cohere_call_{uuid.uuid4().hex[:16]}"
                    ),
                    name=str(getattr(function, "name", None) or ""),
                    arguments=parse_arguments(raw),
                    raw=raw if isinstance(raw, str) else None,
                )
            )
        citations = getattr(message, "citations", None)
        if citations:
            blocks.append(RawBlock("cohere", {"citations": [_block_json(c) for c in citations]}))
        finish = getattr(response, "finish_reason", None)
        finish = finish if isinstance(finish, str) else _enum_name(finish)
        key = finish.upper() if isinstance(finish, str) else None
        has_calls = any(isinstance(block, ToolUseBlock) for block in blocks)
        if has_calls and key in (None, "COMPLETE"):
            reason = "tool_use"
        elif key is None:
            reason = "end_turn"
        else:
            known = _COHERE_FINISH_REASONS.get(key)
            if known is None:
                # ``ERROR`` and ``TIMEOUT`` among them: the generation went wrong.
                raise self._response_error(
                    ProviderResponseError,
                    f"did not finish normally (finish_reason={finish!r})",
                    stop_reason=finish,
                    partial_text="".join(b.text for b in blocks if isinstance(b, TextBlock)),
                    usage=recorded,
                )
            reason = known
        return ModelResponse(tuple(blocks), reason, usage=recorded, model=model, provider="cohere")


# -- Mistral and Cohere wire formats -----------------------------------------------

#: Mistral finish reasons, normalised. ``error`` is left out on purpose: it
#: raises. ``content_filter`` is not in the current SDK's list, but
#: :meth:`MistralProvider.complete` has always treated it as a refusal.
_MISTRAL_FINISH_REASONS: dict[str, str] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "model_length": "context_window_exceeded",
    "content_filter": "refusal",
}

#: Cohere v2 finish reasons, normalised. ``ERROR`` and ``TIMEOUT`` are left
#: out on purpose: they raise.
_COHERE_FINISH_REASONS: dict[str, str] = {
    "COMPLETE": "end_turn",
    "TOOL_CALL": "tool_use",
    "STOP_SEQUENCE": "stop_sequence",
    "MAX_TOKENS": "max_tokens",
}

#: A tool-call id as Mistral writes it. Its API has been known to refuse ids
#: of any other form (other client libraries rewrite them the same way).
_MISTRAL_CALL_ID = re.compile(r"[A-Za-z0-9]{9}")

_BASE62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def _mistral_call_ids(messages: Sequence[Message]) -> dict[str, str]:
    """Every tool-call id in ``messages``, mapped to the id Mistral is sent.

    An id Mistral would accept is kept. Any other is replaced by nine letters
    and digits derived from it (a name-based UUID, in base 62), so the same
    conversation always gets the same ids and a call and its result still
    match. A replacement never takes an id already in use.
    """
    seen = [call.id for message in messages for call in message.tool_calls]
    seen += [result.tool_use_id for message in messages for result in message.tool_results]
    mapping = {original: original for original in seen if _MISTRAL_CALL_ID.fullmatch(original)}
    taken = set(mapping)
    for original in seen:
        if original in mapping:
            continue
        attempt = 0
        while True:
            number = uuid.uuid5(uuid.NAMESPACE_OID, f"{attempt}:{original}").int
            digits = []
            for _ in range(9):
                number, remainder = divmod(number, 62)
                digits.append(_BASE62[remainder])
            candidate = "".join(digits)
            if candidate not in taken:
                break
            attempt += 1
        mapping[original] = candidate
        taken.add(candidate)
    return mapping


def _mistral_chunk_json(chunk: Any) -> dict[str, Any]:
    """A response content chunk as the JSON the API sent for it.

    A chunk type the installed SDK does not know comes wrapped, with the
    payload as received under ``raw``; that payload is what is kept.
    """
    if getattr(chunk, "is_unknown", False) is True:
        raw = getattr(chunk, "raw", None)
        if isinstance(raw, Mapping):
            return dict(raw)
    return _block_json(chunk)


def _mistral_messages(messages: Sequence[Message], system: str | None) -> list[dict[str, Any]]:
    """Messages in Mistral's chat format.

    Mistral's own turns go back as they arrived: reasoning chunks with their
    signatures, text, and tool calls with their arguments exactly as sent.
    Anything else is rebuilt from its neutral fields, and another provider's
    raw blocks are dropped. Each tool result becomes a ``role: "tool"``
    message naming its call, ahead of any user text in the same turn. Call
    ids go through :func:`_mistral_call_ids`.
    """
    ids = _mistral_call_ids(messages)
    names = {call.id: call.name for message in messages for call in message.tool_calls}
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for message in messages:
        mistral_turn = message.provider == "mistral"
        if message.role == "assistant":
            chunks: list[dict[str, Any]] = []
            for block in message.content:
                if isinstance(block, TextBlock):
                    if mistral_turn and isinstance(block.raw, Mapping):
                        chunks.append(dict(block.raw))
                    elif block.text:
                        chunks.append({"type": "text", "text": block.text})
                elif isinstance(block, RawBlock) and block.provider == "mistral":
                    if isinstance(block.payload, Mapping):
                        chunks.append(dict(block.payload))
            calls = [
                {
                    "id": ids[call.id],
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": (
                            call.raw
                            if mistral_turn and isinstance(call.raw, str)
                            else json.dumps(dict(call.arguments), ensure_ascii=False)
                        ),
                    },
                }
                for call in message.tool_calls
            ]
            content: Any = chunks
            if all(chunk.get("type") == "text" for chunk in chunks):
                content = "".join(str(chunk.get("text", "")) for chunk in chunks)
            item: dict[str, Any] = {
                "role": "assistant",
                "content": content or (None if calls else ""),
            }
            if calls:
                item["tool_calls"] = calls
            out.append(item)
            continue
        for result in message.tool_results:
            answer: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": ids[result.tool_use_id],
                "content": result.content,
            }
            if result.tool_use_id in names:
                answer["name"] = names[result.tool_use_id]
            out.append(answer)
        text = message.text
        if text:
            out.append({"role": "user", "content": text})
    return out


def _cohere_tool(spec: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": dict(spec.input_schema),
        },
    }


def _cohere_messages(messages: Sequence[Message], system: str | None) -> list[dict[str, Any]]:
    """Messages in Cohere's v2 chat format.

    Cohere's own turns go back as they arrived: reasoning, text, the
    ``tool_plan``, citations, and tool calls with their arguments exactly as
    sent. Anything else is rebuilt from its neutral fields, and another
    provider's raw blocks are dropped; text another provider wrote before its
    tool calls becomes the ``tool_plan``, which is where Cohere puts such
    text. Each tool result becomes a ``role: "tool"`` message holding one text
    block, ahead of any user text in the same turn.
    """
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for message in messages:
        cohere_turn = message.provider == "cohere"
        if message.role == "assistant":
            item: dict[str, Any] = {"role": "assistant"}
            content: list[dict[str, Any]] = []
            for block in message.content:
                if isinstance(block, TextBlock):
                    if cohere_turn and isinstance(block.raw, Mapping):
                        content.append(dict(block.raw))
                    elif block.text:
                        content.append({"type": "text", "text": block.text})
                elif isinstance(block, RawBlock) and block.provider == "cohere":
                    payload = dict(block.payload) if isinstance(block.payload, Mapping) else {}
                    if "type" in payload:
                        content.append(payload)
                    elif "tool_plan" in payload:
                        item["tool_plan"] = payload["tool_plan"]
                    elif "citations" in payload:
                        item["citations"] = payload["citations"]
            calls = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": (
                            call.raw
                            if cohere_turn and isinstance(call.raw, str)
                            else json.dumps(dict(call.arguments), ensure_ascii=False)
                        ),
                    },
                }
                for call in message.tool_calls
            ]
            if calls and not cohere_turn and "tool_plan" not in item:
                plan = "".join(c["text"] for c in content if c.get("type") == "text")
                content = [c for c in content if c.get("type") != "text"]
                if plan:
                    item["tool_plan"] = plan
            if content:
                item["content"] = content
            elif not calls and "tool_plan" not in item:
                item["content"] = ""
            if calls:
                item["tool_calls"] = calls
            out.append(item)
            continue
        for result in message.tool_results:
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": result.tool_use_id,
                    "content": [{"type": "text", "text": result.content}],
                }
            )
        text = message.text
        if text:
            out.append({"role": "user", "content": text})
    return out


def _cohere_chat_signature(client: Any) -> Any:
    """What ``client.chat`` takes, for :func:`_accepts_keyword`.

    The cohere SDK replaces ``chat`` on each client with a wrapper of its own
    that takes anything, which would send a setting the SDK does not know as a
    keyword and fail locally; the method the class declares has the real
    signature. A stand-in client has no such method, and its own is read.
    """
    declared = getattr(type(client), "chat", None)
    return declared if inspect.isfunction(declared) else client.chat


def _cohere_pass_through(chat: Any, settings: Mapping[str, Any], kwargs: dict[str, Any]) -> None:
    """Add ``settings`` to ``kwargs`` unchanged, the cohere SDK's way.

    A setting ``chat`` takes goes in as a keyword. One it does not goes in
    ``request_options["additional_body_parameters"]``, which the SDK merges
    into the request body, so it still reaches the API rather than failing
    locally. A ``request_options`` the caller gave is kept.
    """
    extra: dict[str, Any] = {}
    for key, value in settings.items():
        if key == "request_options":
            continue
        if _accepts_keyword(chat, key):
            kwargs[key] = value
        else:
            extra[key] = value
    given = settings.get("request_options")
    if not isinstance(given, Mapping) and not extra:
        return
    options: dict[str, Any] = dict(given) if isinstance(given, Mapping) else {}
    if extra:
        body = options.get("additional_body_parameters")
        options["additional_body_parameters"] = {
            **(dict(body) if isinstance(body, Mapping) else {}),
            **extra,
        }
    kwargs["request_options"] = options


class BedrockProvider(ModelProvider):
    """AWS Bedrock provider via the Converse API (uses ``boto3``, imported lazily).

    ``boto3`` is not a test dependency, so the request shape is the documented
    Converse one, checked against botocore's service model where boto3 is
    installed. The response's ``stopReason`` is read: ``max_tokens`` /
    ``model_context_window_exceeded`` raise :class:`TruncatedResponseError`,
    ``content_filtered`` / ``guardrail_intervened`` raise
    :class:`RefusedResponseError`, ``malformed_model_output`` /
    ``malformed_tool_use`` raise :class:`ProviderResponseError`, and blank text
    raises :class:`EmptyResponseError`.

    :meth:`respond` sends tools in ``toolConfig``. boto3 has no async client,
    so :meth:`arespond` runs :meth:`respond` on a worker thread.

    Args:
        sdk_max_retries: Retries botocore itself makes (default ``0``, so its
            retry layer does not stack under the library's
            :class:`~adapt_agent.optimization.retry.RetryPolicy`). ``None``
            keeps botocore's default. Ignored for an injected ``client``.
    """

    name = "bedrock"
    max_temperature = 1.0
    #: Current Claude models think, and thinking counts against ``maxTokens``.
    default_max_tokens = 16000

    def __init__(
        self,
        model: str = BEDROCK_DEFAULT_MODEL,
        *,
        region_name: str | None = None,
        client: Any = None,
        **kw: Any,
    ):
        self._sdk_max_retries = kw.pop("sdk_max_retries", 0)
        super().__init__(model, **kw)
        self._region = region_name or os.environ.get("AWS_REGION", "us-east-1")
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import boto3  # lazy
            except ImportError as exc:  # pragma: no cover
                raise ImportError("BedrockProvider requires 'boto3'") from exc
            client_kwargs: dict[str, Any] = {"region_name": self._region}
            options: dict[str, Any] = {}
            if self.timeout is not None:
                options["read_timeout"] = self.timeout
                options["connect_timeout"] = min(self.timeout, 60.0)
            if self._sdk_max_retries is not None:
                # `total_max_attempts` counts the first request, unlike the
                # legacy-mode `max_attempts`.
                options["retries"] = {
                    "total_max_attempts": self._sdk_max_retries + 1,
                    "mode": "standard",
                }
            if options:
                # botocore ships with boto3.
                config_cls = importlib.import_module("botocore.config").Config
                client_kwargs["config"] = config_cls(**options)
            if not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
                # boto3 builds a client without credentials and fails on the
                # first request; resolve them now (environment, profile, SSO,
                # container or instance role) so a run stops before it starts.
                if boto3.Session().get_credentials() is None:
                    raise ValueError(
                        "The 'bedrock' provider found no AWS credentials: set "
                        "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, AWS_PROFILE or "
                        "AWS_BEARER_TOKEN_BEDROCK, or run where a role is attached."
                    )
            self._client = boto3.client("bedrock-runtime", **client_kwargs)
        return self._client

    def complete(self, prompt: str, **overrides: Any) -> str:
        cfg = self._resolved(overrides)
        sampling = self._sampling(overrides)
        client = self._get_client()
        inference_config: dict[str, Any] = {"maxTokens": cfg["max_tokens"]}
        if "temperature" in sampling:
            inference_config["temperature"] = sampling["temperature"]
        if "top_p" in sampling:
            inference_config["topP"] = sampling["top_p"]
        kwargs: dict[str, Any] = {
            "modelId": self.model,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": inference_config,
        }
        if cfg["system"]:
            kwargs["system"] = [{"text": cfg["system"]}]

        response = self._converse(client, kwargs)
        usage = response.get("usage") if isinstance(response, dict) else None
        if isinstance(usage, dict):
            self._record_usage(usage.get("inputTokens", 0), usage.get("outputTokens", 0))
        message = (response.get("output") or {}).get("message") or {}
        blocks = message.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))
        return self._checked_text(
            text,
            response.get("stopReason"),
            truncated=("max_tokens", "model_context_window_exceeded"),
            refused=("content_filtered", "guardrail_intervened"),
            failed=("malformed_model_output", "malformed_tool_use"),
        )

    def _converse(self, client: Any, kwargs: dict[str, Any]) -> Any:
        """Call ``client.converse``, recovering once from rejected sampling.

        Bedrock nests sampling under ``inferenceConfig``. On a sampling-related
        400, ``temperature`` and ``topP`` are taken out (everything else in it
        stays), the rejection is remembered for this instance, and the call is
        made again. Anything else propagates unchanged.
        """
        try:
            return client.converse(**kwargs)
        except Exception as exc:  # noqa: BLE001 - re-raised unless it is a sampling error
            inference = kwargs.get("inferenceConfig")
            if not isinstance(inference, Mapping):
                raise
            if not (
                any(key in inference for key in _BEDROCK_SAMPLING_KEYS) and _sampling_error(exc)
            ):
                raise
            logger.warning("Bedrock rejected sampling params (%s); retrying without them.", exc)
            self._sampling_rejected = True
            kept = {k: v for k, v in inference.items() if k not in _BEDROCK_SAMPLING_KEYS}
            return client.converse(**{**kwargs, "inferenceConfig": kept})

    # -- tool calling ----------------------------------------------------------

    def respond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        """One Converse turn with client tools (see :meth:`ModelProvider.respond`).

        Tools go in ``toolConfig`` with no ``toolChoice``, so the model decides
        whether to call one. Each result goes back as a ``toolResult`` block;
        a failed or refused call is marked ``status: "error"`` for the models
        Bedrock documents that field for (Claude and Nova). For the rest only
        the result's text can say so, as the harness's own error results do.

        The blocks Bedrock returned, reasoning included, go back exactly as
        they arrived; another provider's turns are rebuilt from their text,
        tool calls and results, and its raw blocks are dropped. Consecutive
        messages with the same role go as one message, since Converse requires
        the roles to alternate.

        ``max_tokens``, ``temperature`` and ``top_p`` are sent in
        ``inferenceConfig`` (merged into one given as a setting), and
        ``effort`` as ``outputConfig.effort``. Any other setting must be a
        Converse request field, such as ``additionalModelRequestFields`` for a
        model's own parameters, and goes in as given. A setting that is not
        one, or one this method builds itself (``modelId``, ``toolConfig``),
        raises ``ValueError`` before any request is made.

        A stop reason that means the call itself went wrong
        (``malformed_model_output``, ``malformed_tool_use``) raises
        :class:`ProviderResponseError`.
        """
        client = self._get_client()
        kwargs, model = self._respond_request(client, messages, tools, system, settings)
        return self._parse_response(self._converse(client, kwargs), model)

    def tunable_settings(self) -> list[SettingSpec]:
        """``effort`` for the Claude models that accept it, else ``temperature``.

        Bedrock caps ``effort`` at ``high`` while extended thinking is off, so
        only the levels up to ``high`` are offered: a higher one could not be
        told apart from it. ``temperature`` only for a model that accepts
        sampling parameters.
        """
        levels = _bedrock_effort_levels(self.model)
        if levels:
            return [SettingSpec("effort", candidates=levels)]
        if self._sampling_rejected or _model_rejects_sampling(self.model):
            return []
        return [SettingSpec("temperature", bounds=(0.0, self.max_temperature))]

    def _respond_request(
        self,
        client: Any,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        system: str | None,
        settings: Mapping[str, Any],
    ) -> tuple[dict[str, Any], str]:
        rest = dict(settings)
        own = sorted(key for key in rest if key in _BEDROCK_OWN_FIELDS)
        if own:
            raise ValueError(
                f"BedrockProvider.respond builds {', '.join(own)} itself; pass the model as "
                "model= and the tools as tools="
            )
        model = rest.pop("model", None) or self.model
        max_tokens = rest.pop("max_tokens", None)
        effort = rest.pop("effort", None)
        sampling: dict[str, Any] = {
            key: rest.pop(key) for key in ("temperature", "top_p") if key in rest
        }
        given = rest.pop("inferenceConfig", None)
        inference: dict[str, Any] = dict(given) if isinstance(given, Mapping) else {}
        if max_tokens is not None or "maxTokens" not in inference:
            inference["maxTokens"] = self.max_tokens if max_tokens is None else max_tokens
        chosen = self._sampling(sampling, model=model)
        if "temperature" in chosen:
            inference["temperature"] = chosen["temperature"]
        if "top_p" in chosen:
            inference["topP"] = chosen["top_p"]
        kwargs: dict[str, Any] = {
            "modelId": model,
            "messages": _bedrock_messages(messages, model),
            "inferenceConfig": inference,
        }
        system = self.system if system is None else system
        if system:
            kwargs["system"] = [{"text": system}]
        if tools:
            kwargs["toolConfig"] = {"tools": [_bedrock_tool(spec) for spec in tools]}
        if effort is not None:
            config = rest.pop("outputConfig", None)
            rest["outputConfig"] = {
                **(dict(config) if isinstance(config, Mapping) else {}),
                "effort": effort,
            }
        known = _bedrock_request_fields(client)
        unknown = sorted(key for key in rest if known is not None and key not in known)
        if unknown:
            raise ValueError(
                f"BedrockProvider.respond got settings that are not Converse request fields: "
                f"{', '.join(unknown)} (a model's own parameters go in "
                "additionalModelRequestFields)"
            )
        kwargs.update(rest)
        return kwargs, model

    def _parse_response(self, response: Any, model: str) -> ModelResponse:
        """A Converse response as a :class:`ModelResponse`, its usage recorded."""
        if not isinstance(response, Mapping):
            raise self._response_error(ProviderResponseError, "returned no response")
        usage = response.get("usage")
        recorded = None
        if isinstance(usage, Mapping):
            recorded = self._record_usage(
                usage.get("inputTokens", 0), usage.get("outputTokens", 0), model=model
            )
        output = response.get("output")
        message = output.get("message") if isinstance(output, Mapping) else None
        content = message.get("content") if isinstance(message, Mapping) else None
        blocks: list[Any] = []
        for item in content or ():
            if not isinstance(item, Mapping):
                continue
            payload = _bedrock_json(item)
            use = payload.get("toolUse")
            if isinstance(payload.get("text"), str):
                blocks.append(TextBlock(payload["text"], raw=payload))
            elif isinstance(use, Mapping) and use.get("type") is None:
                blocks.append(
                    ToolUseBlock(
                        id=str(use.get("toolUseId", "")),
                        name=str(use.get("name", "")),
                        arguments=parse_arguments(use.get("input")),
                        raw=payload,
                    )
                )
            else:
                # Reasoning, server-tool calls and their results: kept, never shown.
                blocks.append(RawBlock("bedrock", payload))
        stop = response.get("stopReason")
        if stop is None:
            reason = "tool_use" if any(isinstance(b, ToolUseBlock) for b in blocks) else "end_turn"
        else:
            known = _BEDROCK_STOP_REASONS.get(stop) if isinstance(stop, str) else None
            if known is None:
                detail = (
                    "did not produce a usable turn"
                    if stop in ("malformed_model_output", "malformed_tool_use")
                    else "stopped for a reason this version does not know"
                )
                raise self._response_error(
                    ProviderResponseError,
                    f"{detail} (stopReason={stop!r})",
                    stop_reason=stop,
                    partial_text="".join(b.text for b in blocks if isinstance(b, TextBlock)),
                    usage=recorded,
                )
            reason = known
        return ModelResponse(tuple(blocks), reason, usage=recorded, model=model, provider="bedrock")


class HuggingFaceProvider(ModelProvider):
    """Hugging Face Inference provider (uses ``huggingface_hub``, imported lazily).

    The response's ``finish_reason`` is read: ``length`` raises
    :class:`TruncatedResponseError`, ``content_filter`` raises
    :class:`RefusedResponseError`, and blank text raises
    :class:`EmptyResponseError`.

    :meth:`respond` sends chat completion requests with function tools, as far
    as the model and the inference provider serving it support them;
    :meth:`arespond` uses ``AsyncInferenceClient``. The clients are built
    without a model, and each request names its own, so a model chosen per
    call (a tuned ``<name>.model``, say) is the one that answers.

    Args:
        async_client: A pre-built ``AsyncInferenceClient`` for
            :meth:`arespond`. When only ``client`` is injected there is nothing
            to build an async twin from, so :meth:`arespond` runs
            :meth:`respond` on a worker thread.
    """

    name = "huggingface"

    def __init__(
        self,
        model: str | None = HUGGINGFACE_DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        client: Any = None,
        async_client: Any = None,
        **kw: Any,
    ):
        hint = "pass a Hub model id your inference provider serves as model="
        super().__init__(_require_model(self.name, model, hint), **kw)
        self._api_key = (
            api_key or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        )
        self._client = client
        self._client_injected = client is not None
        self._async_client = async_client

    def _client_kwargs(self) -> dict[str, Any]:
        # No ``model``: a client bound to one sends it in place of the model a
        # request names.
        kwargs: dict[str, Any] = {"token": self._api_key}
        if self.timeout is not None:
            kwargs["timeout"] = self.timeout
        return kwargs

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from huggingface_hub import InferenceClient  # lazy
            except ImportError as exc:  # pragma: no cover
                raise ImportError("HuggingFaceProvider requires 'huggingface_hub'") from exc
            self._client = InferenceClient(**self._client_kwargs())
        return self._client

    def _get_async_client(self) -> Any:
        """The SDK's async client, or ``None`` when one cannot be derived."""
        if self._async_client is None and not self._client_injected:
            try:
                from huggingface_hub import AsyncInferenceClient  # lazy
            except ImportError as exc:  # pragma: no cover
                raise ImportError("HuggingFaceProvider requires 'huggingface_hub'") from exc
            self._async_client = AsyncInferenceClient(**self._client_kwargs())
        return self._async_client

    def complete(self, prompt: str, **overrides: Any) -> str:
        cfg = self._resolved(overrides)
        client = self._get_client()
        sampling = self._sampling(overrides, client.chat_completion)
        messages = []
        if cfg["system"]:
            messages.append({"role": "system", "content": cfg["system"]})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {"model": self.model, "max_tokens": cfg["max_tokens"], **sampling}
        response = self._call_remembering(
            lambda **kw: client.chat_completion(messages, **kw), kwargs
        )
        usage = getattr(response, "usage", None)
        if usage is not None:
            self._record_usage(
                getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0)
            )
        choice = response.choices[0]
        return self._checked_text(
            getattr(choice.message, "content", None),
            getattr(choice, "finish_reason", None),
            truncated=("length",),
            refused=("content_filter",),
        )

    # -- tool calling ----------------------------------------------------------

    def respond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        """One chat completion turn with function tools (see :meth:`ModelProvider.respond`).

        The request is in the Chat Completions format: tool results go back
        as ``role: "tool"`` messages, and tools are offered with
        ``tool_choice="auto"`` unless a ``tool_choice`` setting says
        otherwise, so the model is not made to call one (some servers force a
        call when no choice is given). A call that arrives with no id, or with
        the id of an earlier call in the same turn, is given a fresh one, so
        each result answers exactly one call.

        Settings ``chat_completion`` does not take go in ``extra_body``. A
        ``finish_reason`` this module does not know raises
        :class:`ProviderResponseError`.
        """
        create = self._get_client().chat_completion
        kwargs, model = self._respond_request(create, messages, tools, system, settings)
        return self._parse_response(self._call_remembering(create, kwargs), model)

    async def arespond(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        system: str | None = None,
        **settings: Any,
    ) -> ModelResponse:
        client = self._get_async_client()
        if client is None:
            return await super().arespond(messages, tools=tools, system=system, **settings)
        acreate = client.chat_completion
        kwargs, model = self._respond_request(acreate, messages, tools, system, settings)
        return self._parse_response(await self._acall_remembering(acreate, kwargs), model)

    def tunable_settings(self) -> list[SettingSpec]:
        """``temperature``, unless the model rejects sampling parameters."""
        if self._sampling_rejected or _model_rejects_sampling(self.model):
            return []
        return [SettingSpec("temperature", bounds=(0.0, min(1.0, self.max_temperature)))]

    def _respond_request(
        self,
        create: Any,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        system: str | None,
        settings: Mapping[str, Any],
    ) -> tuple[dict[str, Any], str]:
        rest = dict(settings)
        model = rest.pop("model", None) or self.model
        max_tokens = rest.pop("max_tokens", None)
        sampling: dict[str, Any] = {
            key: rest.pop(key) for key in ("temperature", "top_p") if key in rest
        }
        system = self.system if system is None else system
        kwargs: dict[str, Any] = {
            "messages": _openai_messages(messages, system, wire="huggingface"),
            "model": model,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            **self._sampling(sampling, create, model=model),
        }
        if tools:
            kwargs["tools"] = [_openai_tool(spec) for spec in tools]
            kwargs["tool_choice"] = rest.pop("tool_choice", "auto")
        _pass_through(create, rest, kwargs)
        return kwargs, model

    def _parse_response(self, response: Any, model: str) -> ModelResponse:
        """A chat completion response as a :class:`ModelResponse`, its usage recorded."""
        usage = getattr(response, "usage", None)
        recorded = None
        if usage is not None:
            recorded = self._record_usage(
                getattr(usage, "prompt_tokens", 0),
                getattr(usage, "completion_tokens", 0),
                model=model,
            )
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise self._response_error(ProviderResponseError, "returned no choices", usage=recorded)
        choice = choices[0]
        finish = getattr(choice, "finish_reason", None)
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        blocks: list[Any] = []
        if isinstance(content, str) and content:
            blocks.append(TextBlock(content))
        seen: set[str] = set()
        for call in getattr(message, "tool_calls", None) or ():
            function = getattr(call, "function", None)
            raw = getattr(function, "arguments", None)
            call_id = getattr(call, "id", None)
            if not isinstance(call_id, str) or not call_id or call_id in seen:
                call_id = f"hf_call_{uuid.uuid4().hex[:16]}"
            seen.add(call_id)
            blocks.append(
                ToolUseBlock(
                    id=call_id,
                    name=str(getattr(function, "name", "") or ""),
                    # Some servers send the arguments as an object, not JSON text.
                    arguments=parse_arguments(raw),
                    raw=raw if isinstance(raw, str) else None,
                )
            )
        has_calls = any(isinstance(block, ToolUseBlock) for block in blocks)
        known = _HUGGINGFACE_FINISH_REASONS.get(finish) if isinstance(finish, str) else None
        if finish is None:
            reason = "tool_use" if has_calls else "end_turn"
        elif known is None:
            raise self._response_error(
                ProviderResponseError,
                f"stopped for a reason this version does not know (finish_reason={finish!r})",
                stop_reason=finish,
                partial_text=content if isinstance(content, str) else "",
                usage=recorded,
            )
        elif has_calls and known == "end_turn":
            # Text Generation Inference reports "eos_token" (or "stop") with tool calls.
            reason = "tool_use"
        else:
            reason = known
        answered = getattr(response, "model", None)
        return ModelResponse(
            tuple(blocks),
            reason,
            usage=recorded,
            model=answered if isinstance(answered, str) and answered else model,
            provider="huggingface",
        )


# -- registry -----------------------------------------------------------------

_PROVIDERS: dict[str, type[ModelProvider]] = {
    "callable": CallableProvider,
    "echo": EchoProvider,
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "openai_responses": OpenAIResponsesProvider,
    "azure_openai": AzureOpenAIProvider,
    "gemini": GeminiProvider,
    "mistral": MistralProvider,
    "cohere": CohereProvider,
    "groq": GroqProvider,
    "together": TogetherProvider,
    "openrouter": OpenRouterProvider,
    "ollama": OllamaProvider,
    "bedrock": BedrockProvider,
    "huggingface": HuggingFaceProvider,
}


def register_provider(name: str, provider_cls: type[ModelProvider]) -> None:
    """Register a custom provider class under ``name`` for :func:`get_provider`."""
    if not (isinstance(provider_cls, type) and issubclass(provider_cls, ModelProvider)):
        raise TypeError("provider_cls must be a ModelProvider subclass")
    _PROVIDERS[name.lower()] = provider_cls


def available_providers() -> list[str]:
    """Return the names of all registered providers."""
    return sorted(_PROVIDERS)


def get_provider(name: str, **kwargs: Any) -> ModelProvider:
    """Instantiate a registered provider by name.

    Args:
        name: Provider key (e.g. ``"anthropic"``, ``"openai"``, ``"echo"``).
        **kwargs: Forwarded to the provider constructor (``model``, ``api_key``,
            ``temperature``, ...).
    """
    key = name.lower()
    cls = _PROVIDERS.get(key)
    if cls is None:
        raise KeyError(f"Unknown provider {name!r}. Available: {available_providers()}")
    return cls(**kwargs)


def as_provider(obj: Any) -> ModelProvider:
    """Coerce a provider, a callable, or a provider name into a :class:`ModelProvider`."""
    if isinstance(obj, ModelProvider):
        return obj
    if isinstance(obj, str):
        return get_provider(obj)
    if callable(obj):
        return CallableProvider(obj)
    raise TypeError(f"Cannot coerce {type(obj)!r} into a ModelProvider")


def _join_text_blocks(content: Any) -> str:
    """Concatenate the *text* blocks of an Anthropic-style content block list.

    Only blocks of ``type == "text"`` count (or, for a block without a
    ``type``, one carrying a string ``text``). Thinking, redacted-thinking,
    tool-use and server-tool blocks are skipped: none of them is the answer,
    and a tool result block can carry a ``text`` field of its own.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                kind = block.get("type")
                text = block.get("text")
            else:
                kind = getattr(block, "type", None)
                text = getattr(block, "text", None)
            if kind is not None and kind != "text":
                continue
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return str(content)


# -- tool-calling wire formats ----------------------------------------------------

#: Anthropic stop reasons, normalised (see ``adapt_agent.core.messages.StopReason``).
_ANTHROPIC_STOP_REASONS: dict[str, str] = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "pause_turn": "pause_turn",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "context_window_exceeded",
    "refusal": "refusal",
    "stop_sequence": "stop_sequence",
    # Server-side compaction with ``pause_after_compaction``: the turn stopped
    # after the compaction block, and continues when the history (that block
    # included) is sent back -- what ``pause_turn`` means.
    "compaction": "pause_turn",
}

#: Chat Completions finish reasons, normalised. ``eos`` and ``end_turn`` are
#: what some OpenAI-compatible gateways report for a normal stop.
_OPENAI_FINISH_REASONS: dict[str, str] = {
    "stop": "end_turn",
    "eos": "end_turn",
    "end_turn": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "max_tokens": "max_tokens",
    "content_filter": "refusal",
}

_ALL_EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")


def _anthropic_effort_levels(model: str | None) -> tuple[str, ...]:
    """The ``effort`` values ``model`` accepts; empty when it takes none.

    Opus 4.5 takes three levels and the 4.6 models four; ``xhigh`` arrived with
    Opus 4.7. Earlier models, Sonnet 4.5 and Haiku 4.5 reject the setting, and
    a model this list does not know gets none rather than a guess.
    """
    lowered = (model or "").lower()
    if "opus-4-5" in lowered:
        return ("low", "medium", "high")
    if "opus-4-6" in lowered or "sonnet-4-6" in lowered:
        return ("low", "medium", "high", "max")
    current = ("opus-4-7", "opus-4-8", "opus-5", "sonnet-5", "haiku-5", "fable-5", "mythos")
    if any(marker in lowered for marker in current):
        return _ALL_EFFORT_LEVELS
    return ()


def _block_json(block: Any) -> dict[str, Any]:
    """A response content block as the JSON the API sent for it.

    SDK models are dumped with ``exclude_unset``, which leaves exactly the keys
    the API returned: sending that back is sending the block back unchanged,
    which thinking blocks require.
    """
    if isinstance(block, Mapping):
        return dict(block)
    dump = getattr(block, "model_dump", None)
    if callable(dump):
        try:
            dumped = dump(mode="json", exclude_unset=True)
        except TypeError:
            dumped = dump()
        if isinstance(dumped, dict):
            return dumped
    if hasattr(block, "__dict__"):
        return {k: v for k, v in vars(block).items() if not k.startswith("_")}
    return {"type": getattr(block, "type", None)}


def _anthropic_messages_api(client: Any, settings: Mapping[str, Any]) -> Any:
    """``client.beta.messages`` when the request names betas, else ``client.messages``.

    A client without the beta API (an old SDK, a stand-in) gets
    ``client.messages``; :meth:`AnthropicProvider._respond_request` then sends
    the betas as a header.
    """
    if settings.get("betas"):
        api = getattr(getattr(client, "beta", None), "messages", None)
        if api is not None:
            return api
    return client.messages


def _beta_names(value: Any) -> list[str]:
    """The ``betas`` setting as a list of names (a single name is accepted)."""
    if value is None:
        return []
    names = [value] if isinstance(value, str) else list(value)
    if not all(isinstance(name, str) and name for name in names):
        raise ValueError(f"betas must be beta names (strings), not {value!r}")
    return list(dict.fromkeys(names))


def _anthropic_tokens(usage: Any) -> tuple[int, int]:
    """``(input, output)`` tokens billed for one Messages API call.

    The top-level counts leave out what a server-side compaction used; those
    tokens are reported in ``usage.iterations`` as ``compaction`` entries, and
    are billed, so they are added here.
    """
    input_tokens = _int(getattr(usage, "input_tokens", 0))
    output_tokens = _int(getattr(usage, "output_tokens", 0))
    for item in getattr(usage, "iterations", None) or ():
        if _field(item, "type") == "compaction":
            input_tokens += _int(_field(item, "input_tokens"))
            output_tokens += _int(_field(item, "output_tokens"))
    return input_tokens, output_tokens


def _field(item: Any, key: str) -> Any:
    return item.get(key) if isinstance(item, Mapping) else getattr(item, key, None)


def _is_gemini_3(model: str | None) -> bool:
    """Whether ``model`` is a Gemini 3 model (or a later major version)."""
    match = re.match(r"(?:models/)?gemini-(\d+)", (model or "").lower())
    return match is not None and int(match.group(1)) >= 3


def _gemini_config_fields() -> frozenset[str] | None:
    """The field names of google-genai's ``GenerateContentConfig``, or ``None``."""
    try:
        from google.genai import types
    except ImportError:  # pragma: no cover - only reached with the SDK missing
        return None
    fields = getattr(types.GenerateContentConfig, "model_fields", None)
    return frozenset(fields) if isinstance(fields, Mapping) else None


def _gemini_part_json(part: Any) -> dict[str, Any]:
    """A google-genai ``Part`` as JSON-safe data (a thought signature as base64)."""
    if isinstance(part, Mapping):
        return dict(part)
    dump = getattr(part, "model_dump", None)
    if callable(dump):
        data = dump(mode="json", exclude_none=True)
        if isinstance(data, dict):
            return data
    return {"text": str(part)}


def _gemini_tool(spec: ToolSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "description": spec.description,
        "parameters_json_schema": dict(spec.input_schema),
    }


def _gemini_contents(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Messages as google-genai ``contents``.

    The parts Gemini produced go back verbatim (their ``raw``), thought
    signatures and all. Anything else is rebuilt from its neutral fields, and
    another provider's raw blocks are dropped. A tool result becomes a
    ``function_response`` part carrying its call's name, and its ``id`` when
    the call had one.
    """
    calls: dict[str, tuple[str, str | None]] = {}
    for message in messages:
        for call in message.tool_calls:
            wire = call.raw.get("function_call") if isinstance(call.raw, Mapping) else None
            wire_id = (
                wire.get("id")
                if message.provider == "gemini" and isinstance(wire, Mapping)
                else call.id
            )
            calls[call.id] = (call.name, wire_id if isinstance(wire_id, str) and wire_id else None)
    out: list[dict[str, Any]] = []
    for message in messages:
        native = message.provider == "gemini"
        parts: list[dict[str, Any]] = []
        for block in message.content:
            if (
                isinstance(block, (TextBlock, ToolUseBlock))
                and native
                and isinstance(block.raw, Mapping)
            ):
                parts.append(dict(block.raw))
            elif isinstance(block, TextBlock):
                if block.text:
                    parts.append({"text": block.text})
            elif isinstance(block, ToolUseBlock):
                parts.append(
                    {
                        "function_call": {
                            "id": block.id,
                            "name": block.name,
                            "args": dict(block.arguments),
                        }
                    }
                )
            elif isinstance(block, ToolResultBlock):
                if block.tool_use_id not in calls:
                    raise ValueError(
                        f"a tool result answers call {block.tool_use_id!r}, which is not "
                        "in the conversation"
                    )
                name, wire_id = calls[block.tool_use_id]
                answer: dict[str, Any] = {
                    "name": name,
                    "response": {("error" if block.is_error else "output"): block.content},
                }
                if wire_id is not None:
                    answer["id"] = wire_id
                parts.append({"function_response": answer})
            elif isinstance(block, RawBlock) and block.provider == "gemini":
                parts.append(dict(block.payload) if isinstance(block.payload, Mapping) else {})
        parts = [part for part in parts if part]
        if parts:
            out.append({"role": "model" if message.role == "assistant" else "user", "parts": parts})
    return out


#: Converse ``stopReason`` values, normalised. ``malformed_model_output`` and
#: ``malformed_tool_use`` are left out on purpose: they mean the call went
#: wrong, and :meth:`BedrockProvider.respond` raises for them.
_BEDROCK_STOP_REASONS: dict[str, str] = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "stop_sequence": "stop_sequence",
    "model_context_window_exceeded": "context_window_exceeded",
    "content_filtered": "refusal",
    "guardrail_intervened": "refusal",
}

#: Sampling keys inside a Converse ``inferenceConfig``.
_BEDROCK_SAMPLING_KEYS: tuple[str, ...] = ("temperature", "topP")

#: Converse request fields :meth:`BedrockProvider.respond` builds from its own
#: arguments (``messages`` and ``system`` cannot be settings at all).
_BEDROCK_OWN_FIELDS: frozenset[str] = frozenset({"modelId", "toolConfig"})

#: Keys whose value in a Converse content block is binary (a blob).
_BEDROCK_BLOB_KEYS: frozenset[str] = frozenset({"bytes", "redactedContent"})

#: Keys whose value in a Converse content block is a JSON document written by
#: the model or a tool: carried as it is, never read for blobs.
_BEDROCK_DOCUMENT_KEYS: frozenset[str] = frozenset({"input", "json"})

#: Chat completion finish reasons, normalised: the OpenAI ones, plus what Text
#: Generation Inference reports (``eos_token``, ``stop_sequence``).
_HUGGINGFACE_FINISH_REASONS: dict[str, str] = {
    "stop": "end_turn",
    "eos": "end_turn",
    "eos_token": "end_turn",
    "end_turn": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "max_tokens": "max_tokens",
    "stop_sequence": "stop_sequence",
    "content_filter": "refusal",
}


def _bedrock_json(value: Any) -> Any:
    """A Converse content block as JSON-safe data: binary values as base64 text.

    boto3 returns blobs (a redacted reasoning block's ``redactedContent``) as
    ``bytes``, which a transcript cannot hold. :func:`_bedrock_wire` turns
    them back.
    """
    if isinstance(value, (bytes, bytearray)):
        return base64.b64encode(bytes(value)).decode("ascii")
    if isinstance(value, Mapping):
        return {str(key): _bedrock_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_bedrock_json(item) for item in value]
    return value


def _bedrock_wire(value: Any) -> Any:
    """A block :func:`_bedrock_json` made, as boto3 takes it: blobs as ``bytes``.

    Only the blob keys outside a JSON document are decoded, so a tool's
    arguments that happen to hold a ``bytes`` key go back unchanged.
    """
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key in _BEDROCK_DOCUMENT_KEYS:
                out[key] = item
            elif key in _BEDROCK_BLOB_KEYS and isinstance(item, str):
                out[key] = base64.b64decode(item)
            else:
                out[key] = _bedrock_wire(item)
        return out
    if isinstance(value, list):
        return [_bedrock_wire(item) for item in value]
    return value


def _bedrock_tool(spec: ToolSpec) -> dict[str, Any]:
    tool: dict[str, Any] = {"name": spec.name, "inputSchema": {"json": dict(spec.input_schema)}}
    if spec.description:
        # Converse refuses an empty description.
        tool["description"] = spec.description
    if spec.strict:
        tool["strict"] = True
    return {"toolSpec": tool}


def _bedrock_result_status(model: str | None) -> bool:
    """Whether Converse takes a tool result's ``status`` for ``model``: Bedrock
    documents it for the Claude and Nova models only."""
    lowered = (model or "").lower()
    return "anthropic." in lowered or "amazon.nova" in lowered


def _bedrock_effort_levels(model: str | None) -> tuple[str, ...]:
    """The ``effort`` levels worth searching for ``model`` on Bedrock.

    Claude models only, at the levels Anthropic's API takes for them, up to
    ``high``: Bedrock caps the setting there while extended thinking is off.
    """
    lowered = (model or "").lower()
    if "anthropic.claude" not in lowered:
        return ()
    return tuple(level for level in _anthropic_effort_levels(lowered) if level in _BEDROCK_EFFORT)


#: The ``effort`` levels Bedrock honours without extended thinking.
_BEDROCK_EFFORT: tuple[str, ...] = ("low", "medium", "high")


def _bedrock_request_fields(client: Any) -> frozenset[str] | None:
    """The Converse request fields botocore knows, or ``None`` for a client
    without a service model (a stand-in)."""
    try:
        shape = client.meta.service_model.operation_model("Converse").input_shape
        return frozenset(shape.members)
    except Exception:  # noqa: BLE001 - anything without botocore's model
        return None


def _bedrock_messages(messages: Sequence[Message], model: str | None) -> list[dict[str, Any]]:
    """Messages as Converse ``messages``.

    The blocks Bedrock produced go back verbatim (their ``raw``), reasoning
    and its signature included. Anything else is rebuilt from its neutral
    fields, and another provider's raw blocks are dropped. A tool result
    becomes a ``toolResult`` block. Neighbouring messages with the same role
    are joined, since Converse requires the roles to alternate.
    """
    with_status = _bedrock_result_status(model)
    out: list[dict[str, Any]] = []
    for message in messages:
        native = message.provider == "bedrock"
        content: list[Any] = []
        for block in message.content:
            if (
                isinstance(block, (TextBlock, ToolUseBlock))
                and native
                and isinstance(block.raw, Mapping)
            ):
                content.append(_bedrock_wire(block.raw))
            elif isinstance(block, TextBlock):
                if block.text:
                    content.append({"text": block.text})
            elif isinstance(block, ToolUseBlock):
                content.append(
                    {
                        "toolUse": {
                            "toolUseId": block.id,
                            "name": block.name,
                            "input": dict(block.arguments),
                        }
                    }
                )
            elif isinstance(block, ToolResultBlock):
                result: dict[str, Any] = {
                    "toolUseId": block.tool_use_id,
                    "content": [{"text": block.content}],
                }
                if block.is_error and with_status:
                    result["status"] = "error"
                content.append({"toolResult": result})
            elif isinstance(block, RawBlock) and block.provider == "bedrock":
                if isinstance(block.payload, Mapping):
                    content.append(_bedrock_wire(block.payload))
        if not content:
            continue
        if out and out[-1]["role"] == message.role:
            out[-1]["content"].extend(content)
        else:
            out.append({"role": message.role, "content": content})
    return out


def _anthropic_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Messages in the Anthropic wire format.

    Blocks Anthropic produced go back verbatim (their ``raw``). Anything else
    is rebuilt from its neutral fields, and another provider's raw blocks are
    dropped: they mean nothing here.
    """
    out: list[dict[str, Any]] = []
    for message in messages:
        native = message.provider == "anthropic"
        content: list[Any] = []
        for block in message.content:
            if isinstance(block, TextBlock):
                if native and isinstance(block.raw, Mapping):
                    content.append(dict(block.raw))
                elif block.text:
                    content.append({"type": "text", "text": block.text})
            elif isinstance(block, ToolUseBlock):
                if native and isinstance(block.raw, Mapping):
                    content.append(dict(block.raw))
                else:
                    content.append(
                        {
                            "type": "tool_use",
                            "id": block.id,
                            "name": block.name,
                            "input": dict(block.arguments),
                        }
                    )
            elif isinstance(block, ToolResultBlock):
                result: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": block.tool_use_id,
                    "content": block.content,
                }
                if block.is_error:
                    result["is_error"] = True
                content.append(result)
            elif isinstance(block, RawBlock) and block.provider == "anthropic":
                content.append(block.payload)
        if content:
            out.append({"role": message.role, "content": content})
    return out


def _anthropic_tool(spec: ToolSpec) -> dict[str, Any]:
    tool: dict[str, Any] = {
        "name": spec.name,
        "description": spec.description,
        "input_schema": dict(spec.input_schema),
    }
    if spec.strict:
        tool["strict"] = True
    return tool


def _openai_messages(
    messages: Sequence[Message], system: str | None, *, wire: str = "openai"
) -> list[dict[str, Any]]:
    """Messages in the Chat Completions wire format.

    An assistant turn's tool calls become ``tool_calls`` (arguments exactly as
    the model sent them, where known: in a message ``wire`` produced), and each
    tool result its own ``role: "tool"`` message, ahead of any user text in the
    same turn.
    """
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for message in messages:
        native = message.provider == wire
        if message.role == "assistant":
            calls = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": (
                            call.raw
                            if native and isinstance(call.raw, str)
                            else json.dumps(dict(call.arguments), ensure_ascii=False)
                        ),
                    },
                }
                for call in message.tool_calls
            ]
            text = message.text
            item: dict[str, Any] = {"role": "assistant", "content": text or (None if calls else "")}
            if calls:
                item["tool_calls"] = calls
            out.append(item)
            continue
        for result in message.tool_results:
            out.append(
                {"role": "tool", "tool_call_id": result.tool_use_id, "content": result.content}
            )
        text = message.text
        if text:
            out.append({"role": "user", "content": text})
    return out


def _openai_tool(spec: ToolSpec) -> dict[str, Any]:
    function: dict[str, Any] = {
        "name": spec.name,
        "description": spec.description,
        "parameters": dict(spec.input_schema),
    }
    if spec.strict:
        function["strict"] = True
    return {"type": "function", "function": function}


def _openai_reasoning_model(model: str | None) -> bool:
    """Whether ``model`` is one of OpenAI's reasoning models: the o-series and
    GPT-5 onwards, but not their ``-chat`` variants."""
    name = (model or "").lower()
    if "-chat" in name:
        return False
    match = re.match(r"(?:o(\d+)|gpt-(\d+))", name)
    if match is None:
        return False
    return match.group(1) is not None or int(match.group(2)) >= 5


def _openai_item_json(item: Any) -> dict[str, Any]:
    """A Responses API output item as JSON-safe data, under its wire names."""
    if isinstance(item, Mapping):
        return dict(item)
    dump = getattr(item, "model_dump", None)
    if callable(dump):
        data = dump(mode="json", exclude_none=True, by_alias=True)
        if isinstance(data, dict):
            return data
    return {"type": "unknown", "value": str(item)}


def _responses_tool(spec: ToolSpec) -> dict[str, Any]:
    # ``strict`` is a required field of a Responses function tool, so it is
    # always sent as the spec says: a schema with optional parameters is not
    # held to strict mode unless the tool asked for it.
    return {
        "type": "function",
        "name": spec.name,
        "description": spec.description,
        "parameters": dict(spec.input_schema),
        "strict": bool(spec.strict),
    }


def _responses_input(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Messages as Responses API ``input`` items.

    The items the Responses API produced go back verbatim (their ``raw``),
    reasoning included. Anything else is rebuilt: an assistant's text as an
    assistant message, its calls as ``function_call`` items, and each tool
    result as a ``function_call_output`` item, ahead of any user text in the
    same turn. Another provider's raw blocks are dropped.
    """
    out: list[dict[str, Any]] = []
    for message in messages:
        native = message.provider == "openai_responses"
        if message.role == "assistant":
            for block in message.content:
                if (
                    isinstance(block, (TextBlock, ToolUseBlock))
                    and native
                    and isinstance(block.raw, Mapping)
                ):
                    out.append(dict(block.raw))
                elif isinstance(block, TextBlock):
                    if block.text:
                        out.append({"role": "assistant", "content": block.text})
                elif isinstance(block, ToolUseBlock):
                    out.append(
                        {
                            "type": "function_call",
                            "call_id": block.id,
                            "name": block.name,
                            "arguments": json.dumps(dict(block.arguments), ensure_ascii=False),
                        }
                    )
                elif isinstance(block, RawBlock) and block.provider == "openai_responses":
                    out.append(dict(block.payload) if isinstance(block.payload, Mapping) else {})
            continue
        for result in message.tool_results:
            out.append(
                {
                    "type": "function_call_output",
                    "call_id": result.tool_use_id,
                    "output": result.content,
                }
            )
        text = message.text
        if text:
            out.append({"role": "user", "content": text})
    return [item for item in out if item]


def _pass_through(create: Any, settings: Mapping[str, Any], kwargs: dict[str, Any]) -> None:
    """Add ``settings`` to ``kwargs`` unchanged.

    A setting the SDK method takes goes in as a keyword; one it does not (a
    newer API field than the installed SDK knows) goes in ``extra_body``, so
    it still reaches the API rather than failing locally.
    """
    extra: dict[str, Any] = {}
    for key, value in settings.items():
        if key != "extra_body" and _accepts_keyword(create, key):
            kwargs[key] = value
        elif key != "extra_body":
            extra[key] = value
    given = settings.get("extra_body")
    if isinstance(given, Mapping) or extra:
        kwargs["extra_body"] = {**(dict(given) if isinstance(given, Mapping) else {}), **extra}


__all__ = [
    "ModelProvider",
    "CallableProvider",
    "EchoProvider",
    "AnthropicProvider",
    "OpenAIProvider",
    "OpenAIResponsesProvider",
    "ProviderResponseError",
    "TruncatedResponseError",
    "RefusedResponseError",
    "EmptyResponseError",
    "StructuredOutputUnsupported",
    "ToolCallingUnsupported",
    "SettingSpec",
    "TokenUsage",
    "RateLimiter",
    "DEFAULT_MODELS",
    "MODEL_REQUIRED_PROVIDERS",
    "register_provider",
    "available_providers",
    "get_provider",
    "as_provider",
]
