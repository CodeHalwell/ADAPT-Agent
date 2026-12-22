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
new one. A call or a tool that overran its timeout may still be running, and keeps
the world open until it ends.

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
from typing import Any, TypeVar

from adapt_agent.exceptions import AdaptError
from adapt_agent.optimization.dataset import Example

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: A task to the context manager that sets its world up and clears it away.
World = Callable[[Example], AbstractContextManager[Any]]


class WorldError(AdaptError):
    """A run could not be graded because of its world: it could not be set up,
    or a tool was still working in it when the run ended.

    That says nothing about the agent: evaluation leaves the row out, as it
    does for a provider that was down, and never scores it 0.
    """


class OpenWorld:
    """A world that is cleared away when the last of its users is done with it.
    Whoever makes it is the first.

    Raises:
        WorldError: It could not be set up.
    """

    def __init__(self, world: World, task: Example):
        self.task = task
        self.users = 1
        self._lock = threading.Lock()
        try:
            self._made = world(task)
            self.deps = self._made.__enter__()
        except Exception as exc:
            raise WorldError(
                f"the world for {task_name(task)} could not be set up: {type(exc).__name__}: {exc}"
            ) from exc

    @contextmanager
    def used(self) -> Iterator[None]:
        """Keep the world open for as long as this lasts.

        Raises:
            WorldError: It has been cleared away.
        """
        with self._lock:
            if not self.users:
                raise WorldError(f"the world for {task_name(self.task)} has been cleared away")
            self.users += 1
        try:
            yield
        finally:
            self.let_go()

    def let_go(self) -> None:
        """Count one user fewer. A world that cannot be cleared away is logged:
        its run has already been graded."""
        with self._lock:
            self.users -= 1
            if self.users:
                return
        try:
            self._made.__exit__(None, None, None)
        except Exception:
            logger.warning(
                "The world for %s could not be cleared away", task_name(self.task), exc_info=True
            )


class HeldWorld:
    """The world of one task's run, kept until the run has been graded. Without
    a world, it holds ``None``.

    It is not the only user. A call to the agent that was given up on, a tool
    that outlived its timeout or a grader whose evaluation was cancelled is still
    running on a thread nobody can stop, and keeps the world open until it ends.
    """

    def __init__(self, world: World | None, task: Example):
        self.deps: Any = None
        self._world = world
        self._task = task
        self._lock = threading.Lock()
        self._held: OpenWorld | None = None
        self._over = False

    def open(self) -> Any:
        """Set up a new world, in place of the last one, and return what it yields.

        Raises:
            WorldError: It could not be set up.
        """
        self._keep(None)
        made = OpenWorld(self._world or no_world, self._task)
        self._keep(made)
        return made.deps

    def close(self) -> None:
        """Let go of the world, and of any that is still being set up."""
        self._keep(None, over=True)

    @contextmanager
    def used(self) -> Iterator[OpenWorld]:
        """Keep the world that is open now open for as long as this lasts.

        Raises:
            WorldError: The run is over.
        """
        world = self._held
        if world is None:
            raise WorldError(f"the run of {task_name(self._task)} is over")
        with world.used():
            yield world

    @contextmanager
    def for_call(self) -> Iterator[None]:
        """Run the agent in the world that is open.

        Raises:
            WorldError: The run is over, or a tool is still working in the
                world, which could change while it is graded.
        """
        with self.used() as world:
            token = _HELD.set(world)
            try:
                yield
            finally:
                _HELD.reset(token)
        if self._world is not None and world.users > 1:
            raise WorldError(
                f"a tool that overran was still working in the world for {task_name(self._task)} "
                "when the run ended: give the tool longer, or make it async so that it can be "
                "stopped"
            )

    def _keep(self, made: OpenWorld | None, *, over: bool = False) -> None:
        """Hold ``made`` in place of the last world. Once the run is over, hold nothing."""
        with self._lock:
            self._over = self._over or over
            unwanted = [self._held, made if self._over else None]
            self._held = None if self._over else made
            self.deps = None if self._held is None else self._held.deps
        for world in unwanted:
            if world is not None:
                world.let_go()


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
def showing(held: HeldWorld) -> Iterator[None]:
    """Let :func:`current_world` and :func:`in_world` find ``held``."""
    token = _HELD.set(held)
    try:
        yield
    finally:
        _HELD.reset(token)


@contextmanager
def holding_world(world: World, task: Example) -> Iterator[HeldWorld]:
    """Hold ``task``'s worlds for :func:`current_world`, and close the last one
    at the end."""
    held = HeldWorld(world, task)
    with showing(held):
        try:
            yield held
        finally:
            held.close()


def current_world(default: Any = None) -> Any:
    """What the world of the row being evaluated yielded, or ``default`` when
    the evaluation has no world. A runner or a metric of your own can call it."""
    held = _HELD.get()
    return default if held is None else held.deps


def in_world(call: Callable[..., _T], /, *args: Any, **kwargs: Any) -> _T:
    """Call ``call`` on a worker thread, which keeps the run's world open until
    it returns: whoever is waiting for it may give up sooner."""
    held = _HELD.get()
    if held is None:
        return call(*args, **kwargs)
    with held.used():
        return call(*args, **kwargs)


__all__ = ["World", "WorldError", "current_world"]
