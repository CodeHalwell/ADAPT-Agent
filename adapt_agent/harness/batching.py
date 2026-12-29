"""One call to the sampler for many runs: :class:`Batches`. Internal.

A model on a GPU answers a batch of prompts in little more time than it answers
one. The runs of a :func:`~adapt_agent.harness.collecting.collect` go on at once,
so while each waits for its next reply their prompts can be sampled together, if
the :class:`~adapt_agent.harness.policy.SampledPolicy` has a ``sample_batch``.

- **A batch goes when every run is waiting for a reply.** Until then the runs that
  are waiting give the rest, which are using a tool, the time to join them.
- **It never waits long.** After :data:`MAX_WAIT` seconds it goes without the rest.
  A slow tool then holds nobody up for long, and runs cannot wait for one another
  for ever, as they would if a hook let only a few of them ask the model at once.
- **One batch at a time**, as there is one model.
- **A run that gives up waiting**, at its time limit say, leaves the others' batch as
  it was.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from adapt_agent.harness.policy import Sample, SampledPolicy

#: The most seconds a prompt waits for other runs to join it, once the model is free.
MAX_WAIT = 1.0


@dataclasses.dataclass(eq=False)
class Asked:
    """A prompt waiting to be sampled: whose run it is for, and where its reply goes."""

    run: object
    policy: SampledPolicy
    prompt: Sequence[int]
    max_tokens: int | None
    reply: asyncio.Future[Sample]


class Batches:
    """The prompts of runs that are going on at once, in one event loop."""

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        # The runs whose agent is still at work.
        self._runs: set[object] = set()
        self._queue: list[Asked] = []
        #: Set while every one of those runs is waiting for a reply.
        self._full = asyncio.Event()
        self._worker: asyncio.Task[None] | None = None

    @contextlib.contextmanager
    def run(self) -> Iterator[None]:
        """One run, from before its world is set up until its agent has finished.
        Batches wait for it, and the policy finds them from anywhere inside it."""
        run = object()
        self._runs.add(run)
        inside = CURRENT.set((self, run))
        try:
            yield
        finally:
            CURRENT.reset(inside)
            self._runs.discard(run)
            self._look()

    async def sample(
        self, run: object, policy: SampledPolicy, prompt: Sequence[int], max_tokens: int | None
    ) -> Sample:
        """The reply to ``prompt``, sampled with those of the other runs."""
        asked = Asked(run, policy, prompt, max_tokens, self._loop.create_future())
        self._queue.append(asked)
        self._look()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._work())
        return await asked.reply

    async def close(self) -> None:
        """Stop the batch that is being sampled, if the runs were cancelled."""
        if self._worker is not None:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)

    def _look(self) -> None:
        """Note whether every run is waiting. One that gave up is not."""
        waiting = {asked.run for asked in self._queue if not asked.reply.done()}
        if self._runs <= waiting:
            self._full.set()
        else:
            self._full.clear()

    async def _work(self) -> None:
        """Sample what is waiting, a batch at a time, until nothing is."""
        while self._queue:
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(MAX_WAIT):
                    await self._full.wait()
            queue, self._queue = self._queue, []
            self._look()
            for batch in alike(queue):
                await answer(batch)


#: The batches a run is part of, and the run; ``None`` outside a collection.
CURRENT: contextvars.ContextVar[tuple[Batches, object] | None] = contextvars.ContextVar(
    "adapt_batches", default=None
)


def joined() -> tuple[Batches, object] | None:
    """The batches this code can wait for, and the run it is in. ``None`` outside a
    collection, and on another event loop: a judge that asks the policy as it grades
    a run is on a thread of its own, and its run has ended."""
    current = CURRENT.get()
    here = current is not None and current[0]._loop is asyncio.get_running_loop()
    return current if here else None


def alike(queue: Iterable[Asked]) -> Iterable[list[Asked]]:
    """``queue`` in batches one call can sample: one policy, and one token limit."""
    batches: dict[tuple[int, Any], list[Asked]] = {}
    for asked in queue:
        batches.setdefault((id(asked.policy), asked.max_tokens), []).append(asked)
    return batches.values()


async def answer(batch: Sequence[Asked]) -> None:
    """Sample ``batch`` and give each run its reply, or the error there was."""
    batch = [asked for asked in batch if not asked.reply.done()]
    if not batch:
        return
    policy, max_tokens = batch[0].policy, batch[0].max_tokens
    try:
        samples = await policy.sample_together([asked.prompt for asked in batch], max_tokens)
    except Exception as exc:  # noqa: BLE001 - raised in every run that was waiting
        for asked in batch:
            if not asked.reply.done():
                asked.reply.set_exception(exc)
        return
    for asked, sample in zip(batch, samples, strict=True):
        if not asked.reply.done():
            asked.reply.set_result(sample)


__all__ = ["Batches"]
