"""A plain function called from async code may raise any exception.

asyncio runs such a function on a worker thread and hands its outcome back
through a future. A future cannot carry a ``StopIteration``: before Python 3.13,
whoever awaited the call then waited for ever. The ``CancelledError`` of a
cancelled job in a pool became a cancellation of the run.
"""

from __future__ import annotations

import ast
import asyncio
import contextvars
import threading
from collections.abc import Coroutine
from concurrent.futures import CancelledError, Future
from pathlib import Path
from typing import Any

import pytest

import adapt_agent
from adapt_agent._threads import on_worker_thread
from adapt_agent.adversarial import AdversarialDefense
from adapt_agent.harness import Agent, Hooks, ScriptedProvider, tool
from adapt_agent.harness.testing import reply, tool_calls
from adapt_agent.optimization import CallableProvider


def in_time(work: Coroutine[Any, Any, Any]) -> Any:
    """``work``'s result; a ``TimeoutError`` if it is still waiting after ten seconds."""

    async def limited() -> Any:
        return await asyncio.wait_for(work, 10)

    return asyncio.run(limited())


def runs_out(*args: Any, **kwargs: Any) -> Any:
    return next(iter(()))


def asks_a_cancelled_job(*args: Any, **kwargs: Any) -> Any:
    job: Future[str] = Future()
    job.cancel()
    return job.result()


UNCARRIED = [(runs_out, StopIteration), (asks_a_cancelled_job, CancelledError)]


# -- the helper --------------------------------------------------------------------


@pytest.mark.parametrize(("function", "raised"), UNCARRIED)
def test_an_exception_that_a_future_cannot_carry_becomes_a_runtime_error(
    function: Any, raised: type[Exception]
) -> None:
    with pytest.raises(RuntimeError, match=f"raised {raised.__name__}") as caught:
        in_time(on_worker_thread(function))
    assert type(caught.value.__cause__) is raised


def test_any_other_exception_comes_out_as_it_is() -> None:
    error = ValueError("no such order")

    def fails() -> None:
        raise error

    with pytest.raises(ValueError) as caught:
        in_time(on_worker_thread(fails))
    assert caught.value is error


def test_a_call_gets_its_arguments_and_the_callers_context() -> None:
    who = contextvars.ContextVar("who", default="nobody")

    def look(*args: Any, **kwargs: Any) -> Any:
        return args, kwargs, who.get()

    async def main() -> Any:
        who.set("the caller")
        return await on_worker_thread(look, 1, call="c", args="a", self="s")

    assert in_time(main()) == ((1,), {"call": "c", "args": "a", "self": "s"}, "the caller")


def test_the_package_reaches_a_worker_thread_only_through_the_helper() -> None:
    """``asyncio.to_thread`` called anywhere else would bring the hang back there."""
    package = Path(adapt_agent.__file__).parent
    found = [
        f"{path.relative_to(package)}:{node.lineno}"
        for path in sorted(package.rglob("*.py"))
        if path.name != "_threads.py"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Attribute) and node.attr in ("to_thread", "run_in_executor")
    ]
    assert found == []


# -- an agent's run ----------------------------------------------------------------


def agent_with(look_up: Any, **settings: Any) -> Agent:
    """An agent that calls the tool ``look_up`` once, then answers."""
    script = [tool_calls(("look_up", {"order": "A1"})), reply("done")]
    return Agent(model=ScriptedProvider(script), tools=[look_up], **settings)


@pytest.mark.parametrize(("function", "raised"), UNCARRIED)
def test_a_plain_tool_that_raises_one_is_a_failed_call(
    function: Any, raised: type[Exception]
) -> None:
    @tool
    def look_up(order: str) -> str:
        """Look an order up."""
        return function(order)

    result = in_time(agent_with(look_up).arun("Where is order A1?"))
    assert result.output == "done"
    [call] = result.trajectory.tool_calls
    assert call.result == "Tool 'look_up' failed: RuntimeError"


def test_an_approver_that_raises_one_does_not_approve() -> None:
    ran: list[str] = []

    @tool(needs_approval=True)
    def look_up(order: str) -> str:
        """Look an order up."""
        ran.append(order)
        return "in transit"

    result = in_time(agent_with(look_up, approve=runs_out).arun("Where is order A1?"))
    assert result.output == "done"
    assert ran == []


def test_a_model_given_as_a_function_fails_the_run() -> None:
    with pytest.raises(RuntimeError, match="StopIteration"):
        in_time(CallableProvider(runs_out).acomplete("hello"))


def test_a_plain_hook_around_a_tool_fails_the_run() -> None:
    class Broken(Hooks):
        def around_tool(self, *args: Any) -> Any:
            return runs_out()

    @tool
    def look_up(order: str) -> str:
        """Look an order up."""
        return "in transit"

    with pytest.raises(RuntimeError, match="StopIteration"):
        in_time(agent_with(look_up, hooks=[Broken()]).arun("Where is order A1?"))


def test_a_run_can_still_be_cancelled_while_a_plain_tool_works() -> None:
    """Only the job's own ``CancelledError`` is a failed call; asyncio's still ends the run."""
    at_work, released = threading.Event(), threading.Event()

    @tool
    def look_up(order: str) -> str:
        """Look an order up."""
        at_work.set()
        released.wait(10)
        return "in transit"

    async def main() -> str:
        running = asyncio.ensure_future(agent_with(look_up).arun("Where is order A1?"))
        assert await asyncio.to_thread(at_work.wait, 10)
        running.cancel()
        try:
            return (await running).output
        except asyncio.CancelledError:
            return "cancelled"
        finally:
            released.set()

    assert in_time(main()) == "cancelled"


# -- a detector's classifier -------------------------------------------------------


@pytest.mark.parametrize("limit", [None, 5.0])
def test_a_classifier_that_raises_one_counts_as_failed(limit: float | None) -> None:
    defense = AdversarialDefense(classifier=runs_out, classifier_timeout=limit)
    [found] = in_time(defense.aanalyze_input("What is the capital of France?"))["details"]
    # Not a TimeoutError: a classifier with a limit used to take all of it.
    assert (found["threat"], found["indicator"]) == ("classifier_error", "RuntimeError")
