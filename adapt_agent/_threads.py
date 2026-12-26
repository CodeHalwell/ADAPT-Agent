"""Running a plain function on a worker thread, from async code."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import CancelledError
from typing import ParamSpec, TypeVar

_P = ParamSpec("_P")
_T = TypeVar("_T")


def carried(call: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """``call(...)``, with a ``StopIteration`` raised as a ``RuntimeError``.

    ``next()`` on nothing is enough to raise one, and an asyncio future cannot
    carry it: before Python 3.13, whoever awaited the call then waited for ever.
    A coroutine turns one into a ``RuntimeError`` as well.
    """
    try:
        return call(*args, **kwargs)
    except StopIteration as exc:
        raise RuntimeError("a function called from async code raised StopIteration") from exc


async def on_worker_thread(call: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """:func:`asyncio.to_thread`, for a ``call`` that may raise any ``Exception``.

    What ``call`` runs is often a user's own function. asyncio changes two of the
    exceptions it could raise: a ``StopIteration`` (see :func:`carried`), and the
    ``CancelledError`` of a cancelled job in a thread or process pool, which it
    takes for a cancellation of the task awaiting this. Both are raised here as a
    ``RuntimeError``. The package calls this and never ``asyncio.to_thread``
    itself, and a test keeps it so.
    """

    def work() -> _T:
        try:
            return carried(call, *args, **kwargs)
        except CancelledError as exc:
            raise RuntimeError("a function called from async code raised CancelledError") from exc

    return await asyncio.to_thread(work)
