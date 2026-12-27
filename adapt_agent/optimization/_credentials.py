"""API keys: read so that they can be sent, and kept out of error messages."""

from __future__ import annotations

import functools
import inspect
import os
import re
from collections.abc import Callable
from typing import Any

from adapt_agent.optimization.retry import exception_chain

#: How HTTP clients (httpx, http.client, requests) refuse a header, up to where they quote its value.
_REFUSED_HEADER = re.compile(
    r"\b(?:illegal|invalid)\b.{0,100}\bheader value:? b?['\"]", re.IGNORECASE
)


def read_key(given: Any, *variables: str) -> Any:
    """The key ``given``, else the first that the environment ``variables`` hold, else ``None``.

    The white space around it is dropped. A key read from a file often ends in a
    line break, which a request header cannot hold. A key that is not text is left
    as it is: some SDKs take a function that returns one.
    """
    for key in (given, *map(os.environ.get, variables)):
        if isinstance(key, str):
            key = key.strip()
        if key:
            return key
    return None


def refused_header(exc: BaseException) -> ValueError | None:
    """The error to raise instead of ``exc`` if it quotes a request's header, else ``None``.

    An HTTP client that refuses to send a header quotes its value, and the header
    with a line break in it is most often the one that holds the API key. The text
    of ``exc``, or of an error it was raised from, would then put the key into every
    log, report and traceback it reaches.
    """
    if not any(_REFUSED_HEADER.search(str(link)) for link in exception_chain(exc)):
        return None
    error = ValueError(
        "The request was not sent: one of its headers holds a line break or another character "
        "that no header may hold. Most often that is the API key, so check how it is set. "
        "The HTTP client's own error is left out, as it quotes the header."
    )
    error.adapt_fatal = True  # type: ignore[attr-defined]  # the next request would fail as well
    return error


def hides_keys(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``fn``, a function or coroutine function, to raise :func:`refused_header`'s error."""

    @functools.wraps(fn)
    def called(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            error = refused_header(exc)
            if error is None:
                raise
        raise error  # outside the handler, so that it does not carry ``exc`` with it

    @functools.wraps(fn)
    async def awaited(*args: Any, **kwargs: Any) -> Any:
        try:
            return await fn(*args, **kwargs)
        except Exception as exc:
            error = refused_header(exc)
            if error is None:
                raise
        raise error

    return awaited if inspect.iscoroutinefunction(fn) else called
