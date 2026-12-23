"""A wall-clock budget shared by every scanner working on one payload.

:class:`~adapt_agent.core.governance.GovernanceGate` gives a payload
``max_scan_seconds``. Reading the clock only *between* strings left one string
free to overrun the budget by its own scan time, so the budget travels with the
scan instead: the gate opens it with :func:`scan_deadline`, and the firewall and
the detector call :func:`check_deadline` between their own steps -- one
normalization chunk, one view, one rule, one blocked pattern. Every such step is
a single linear pass, so the overrun is one pass over one string, not one
string's whole analysis.

A context variable rather than a parameter: the scanners' public signatures do
not change, a scan started from a worker thread or a task carries its own
budget, and code that never opens one pays a single ``ContextVar.get``. The
harness's check of a call against its tool's schema opens one too.

Nothing here starts a thread or a process. A step that is running is not
interrupted; it is the next step that does not start.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class ScanDeadlineExceeded(Exception):
    """The scan budget ran out before a verdict was reached.

    Raised by :func:`check_deadline` and caught by the scanner that owns the
    verdict, which reports it as unsafe: text that was not read is not clean.
    """


class Deadline:
    """When one scan must stop, and whether anything was abandoned because of it.

    ``exceeded`` is set once any step has seen the deadline pass. The gate
    reads it afterwards: a scan cut short is a ``scan_timeout``.
    """

    __slots__ = ("at", "exceeded")

    def __init__(self, at: float) -> None:
        self.at = at
        self.exceeded = False

    def expired(self) -> bool:
        """Whether the budget is spent; remembers a ``True`` answer."""
        if self.exceeded or time.monotonic() > self.at:
            self.exceeded = True
            return True
        return False

    def remaining(self) -> float:
        """Seconds left, never negative."""
        return max(0.0, self.at - time.monotonic())


_ACTIVE: ContextVar[Deadline | None] = ContextVar("adapt_agent_scan_deadline", default=None)


@contextmanager
def scan_deadline(seconds: float | None) -> Iterator[Deadline | None]:
    """Give the scans run inside the block ``seconds`` of wall-clock time.

    ``None`` opens no budget (an enclosing one, if any, stays in force). A
    nested budget can only shorten the enclosing one, and reports back to it:
    a scan abandoned inside is abandoned for the outer scan too.
    """
    if seconds is None:
        yield _ACTIVE.get()
        return
    outer = _ACTIVE.get()
    at = time.monotonic() + seconds
    if outer is not None:
        at = min(at, outer.at)
    deadline = Deadline(at)
    token = _ACTIVE.set(deadline)
    try:
        yield deadline
    finally:
        _ACTIVE.reset(token)
        if outer is not None and deadline.exceeded:
            outer.exceeded = True


def active_deadline() -> Deadline | None:
    """The budget in force for the current scan, if any."""
    return _ACTIVE.get()


def check_deadline() -> None:
    """Stop the current scan if its budget is spent.

    Raises:
        ScanDeadlineExceeded: a budget is in force and has run out.
    """
    deadline = _ACTIVE.get()
    if deadline is not None and deadline.expired():
        raise ScanDeadlineExceeded


def remaining_seconds() -> float | None:
    """Seconds left of the budget in force, or ``None`` when there is none."""
    deadline = _ACTIVE.get()
    return None if deadline is None else deadline.remaining()


__all__ = [
    "Deadline",
    "ScanDeadlineExceeded",
    "active_deadline",
    "check_deadline",
    "remaining_seconds",
    "scan_deadline",
]
