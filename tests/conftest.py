"""Shared pytest configuration."""

import asyncio
import os
import warnings

import pytest

# The OpenAI Agents SDK exports traces to the network unless told otherwise, and
# prints a notice about the missing API key when it cannot. Tests are offline:
# switch the exporter off before any test module imports the SDK.
os.environ.setdefault("OPENAI_AGENTS_DISABLE_TRACING", "1")

try:
    from hypothesis import HealthCheck, settings
except ImportError:  # pragma: no cover - hypothesis is a dev dependency
    pass
else:
    # No per-example deadline: several properties drive an event loop per
    # example, and a slow CI runner should not turn that into a flaky failure.
    settings.register_profile(
        "default",
        max_examples=100,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    # Under CI the same examples every run: a property that fails must fail for
    # the change that broke it, not at random on someone else's pull request.
    settings.register_profile("ci", parent=settings.get_profile("default"), derandomize=True)
    settings.load_profile("ci" if os.environ.get("CI") else "default")


@pytest.fixture(autouse=True)
def _close_the_default_event_loop():
    """Close the thread's default event loop a test left behind.

    Some frameworks' sync entry points (OpenAI Agents, Pydantic AI) run on the
    thread's default loop and never close it. Left to the garbage collector it
    surfaces as an "unclosed socket" ResourceWarning inside whichever later
    test happens to be running, which warnings-as-errors turns into a failure
    there. ``asyncio.run`` cleans up after itself, so this only finds a loop
    when a test (or a framework under test) set one and left it.
    """
    yield
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            policy = asyncio.get_event_loop_policy()
        except Exception:  # pragma: no cover - a policy is always available
            return
    loop = getattr(getattr(policy, "_local", None), "_loop", None)
    if loop is None or loop.is_running():
        return
    if not loop.is_closed():
        loop.close()
    asyncio.set_event_loop(None)
