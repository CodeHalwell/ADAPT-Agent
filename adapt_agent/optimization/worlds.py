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
new one.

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
from contextlib import AbstractContextManager, contextmanager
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


class HeldWorld:
    """One task's world while it is open. Without a world, it holds ``None``.

    A lock makes :meth:`close` wait for an :meth:`open` that is still going on
    another thread, so a cancelled run leaves no world behind.
    """

    def __init__(self, world: World | None, task: Example):
        self.deps: Any = None
        self._world = world
        self._task = task
        self._lock = threading.Lock()
        self._open: AbstractContextManager[Any] | None = None

    def open(self) -> Any:
        """Set up a new world, in place of the one that is open, and return
        what it yields.

        Raises:
            WorldError: It could not be set up.
        """
        self.close()
        if self._world is None:
            return None
        with self._lock:
            try:
                made = self._world(self._task)
                self.deps = made.__enter__()
            except Exception as exc:
                raise WorldError(
                    f"the world for {task_name(self._task)} could not be set up: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            self._open = made
        return self.deps

    def close(self) -> None:
        """Clear the world away. One that cannot be is logged: its run has
        already been graded."""
        with self._lock:
            held, self._open, self.deps = self._open, None, None
            if held is None:
                return
            try:
                held.__exit__(None, None, None)
            except Exception:
                logger.warning(
                    "The world for %s could not be cleared away",
                    task_name(self._task),
                    exc_info=True,
                )


def task_name(task: Example) -> str:
    """How a message names ``task``: its id, or the start of its input."""
    given = (task.metadata or {}).get("id")
    text = str(task.inputs if given is None else given)
    return repr(text if len(text) <= 60 else f"{text[:57]}...")


_HELD: contextvars.ContextVar[HeldWorld | None] = contextvars.ContextVar(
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
