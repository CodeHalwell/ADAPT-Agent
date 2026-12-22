"""A fresh world for every run: its database, its files, its sandbox.

An agent that changes things needs something to change, and no run should find
what the last one left behind. A *world* is a function of the task (a golden
row) that returns a context manager::

    @contextmanager
    def shop(task):
        with ShopDb.from_fixture(task.metadata["fixture"]) as db:
            yield db

What it yields is given to the run as its ``deps``. The world stays open until
the run has been graded, so a grader can look at what the run did and not only
at what it says it did, and then it is closed. A run that is tried again gets a
new one. A call that evaluation gave up on at its ``timeout`` keeps its world
until it ends.

:func:`~adapt_agent.optimization.evals.evaluate_agent`, a harness agent's
``optimize`` and :func:`~adapt_agent.harness.collecting.collect` take
``world=``. A plain function's tools run on worker threads and grading may too,
so whatever the world yields must allow that: open SQLite with
``check_same_thread=False``.
"""

from __future__ import annotations

import contextvars
import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

from adapt_agent.exceptions import AdaptError
from adapt_agent.optimization.dataset import Example

logger = logging.getLogger(__name__)

#: A task to the context manager that sets its world up and clears it away.
World = Callable[[Example], AbstractContextManager[Any]]


class WorldError(AdaptError):
    """A run's world could not be set up, so there was no run to grade.

    That says nothing about the agent: evaluation leaves the row out, as it
    does for a provider that was down, and never scores it 0.
    """


class OpenWorld:
    """A world that is cleared away when the last of its users lets go of it.

    Raises:
        WorldError: It could not be set up.
    """

    def __init__(self, world: World, task: Example):
        self._task = task
        self._users = 1
        self._lock = threading.Lock()
        try:
            self._made = world(task)
            self.deps = self._made.__enter__()
        except Exception as exc:
            raise WorldError(
                f"the world for {task_name(task)} could not be set up: {type(exc).__name__}: {exc}"
            ) from exc

    def share(self) -> None:
        """Count one more user."""
        with self._lock:
            self._users += 1

    def let_go(self) -> None:
        """Count one user fewer. A world that cannot be cleared away is logged:
        its run has already been graded."""
        with self._lock:
            self._users -= 1
            if self._users:
                return
        try:
            self._made.__exit__(None, None, None)
        except Exception:
            logger.warning(
                "The world for %s could not be cleared away", task_name(self._task), exc_info=True
            )


class HeldWorld:
    """The world of one task's run, kept until the run has been graded. Without
    a world, it holds ``None``.

    Each call to the agent has a new one, which the call and this both use. So a
    call that was given up on, and is still running, does not find it gone.
    """

    def __init__(self, world: World | None, task: Example):
        self.deps: Any = None
        self._world = world or no_world
        self._task = task
        self._lock = threading.Lock()
        self._held: OpenWorld | None = None
        self._over = False

    @contextmanager
    def for_call(self) -> Iterator[Any]:
        """Set up a new world for one call to the agent, once the last one has
        been let go of, and give what it yields.

        Raises:
            WorldError: It could not be set up.
        """
        self._keep(None)
        made = OpenWorld(self._world, self._task)
        token = _HELD.set(made)
        try:
            self._keep(made)
            yield made.deps
        finally:
            _HELD.reset(token)
            made.let_go()

    def open(self) -> Any:
        """Set up a new world, in place of the last one, and return what it yields."""
        with self.for_call() as deps:
            return deps

    def close(self) -> None:
        """Let go of the world, and of any that is still being set up."""
        self._keep(None, over=True)

    def _keep(self, made: OpenWorld | None, *, over: bool = False) -> None:
        """Hold ``made`` in place of the last world, unless the run is over."""
        with self._lock:
            self._over = self._over or over
            kept = None if self._over else made
            if kept is not None:
                kept.share()
            last, self._held = self._held, kept
            self.deps = None if kept is None else kept.deps
        if last is not None:
            last.let_go()


def no_world(task: Example) -> AbstractContextManager[None]:
    return nullcontext()


def task_name(task: Example) -> str:
    """How a message names ``task``: its id, or the start of its input."""
    given = (task.metadata or {}).get("id")
    text = str(task.inputs if given is None else given)
    return repr(text if len(text) <= 60 else f"{text[:57]}...")


_HELD: contextvars.ContextVar[HeldWorld | OpenWorld | None] = contextvars.ContextVar(
    "adapt_agent_world", default=None
)


@contextmanager
def holding_world(world: World, task: Example) -> Iterator[HeldWorld]:
    """Hold ``task``'s worlds for :func:`current_world`, and close the last one
    at the end."""
    held = HeldWorld(world, task)
    token = _HELD.set(held)
    try:
        yield held
    finally:
        _HELD.reset(token)
        held.close()


def current_world(default: Any = None) -> Any:
    """What the world of the row being evaluated yielded, or ``default`` when
    the evaluation has no world. A runner or a metric of your own can call it."""
    held = _HELD.get()
    return default if held is None else held.deps


__all__ = ["World", "WorldError", "current_world"]
