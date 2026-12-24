"""An agent may change the input it is given, and the dataset must not notice.

An agent that added its answer to the messages it was handed wrote it into the golden
dataset. The next agent to be scored on the row, or the next candidate of a tuning run,
found the answer in its input.
"""

from __future__ import annotations

import asyncio
import threading
from copy import deepcopy
from typing import Any

import pytest

from adapt_agent.evaluation import EvaluationHarness, GoldenDataset, evaluate_agent, exact_match
from adapt_agent.optimization.evaluation import own_copy
from adapt_agent.optimization.retry import RetryPolicy

QUESTION = {"role": "user", "content": "Capital of France?"}
ANSWER = {"role": "assistant", "content": "Paris"}


def dataset(inputs: Any = None, **columns: Any) -> GoldenDataset:
    given = [dict(QUESTION)] if inputs is None else inputs
    return GoldenDataset.from_list([{"input": given, "expected": "Paris", **columns}])


def adding(messages: list[dict[str, Any]]) -> str:
    messages.append(dict(ANSWER))
    return "Paris"


async def adding_later(messages: list[dict[str, Any]]) -> str:
    return adding(messages)


def test_an_agents_answer_is_not_there_for_the_next_one() -> None:
    def last_said(messages: list[dict[str, Any]]) -> str:
        said = [m["content"] for m in messages if m["role"] == "assistant"]
        return said[-1] if said else "no idea"

    data = dataset()
    assert evaluate_agent(adding, data, metrics="exact_match").score == 1.0
    assert evaluate_agent(last_said, data, metrics="exact_match").score == 0.0


@pytest.mark.parametrize("settings", [{}, {"concurrency": 2}, {"timeout": 30}])
def test_a_row_stays_as_it_was(settings: dict[str, Any]) -> None:
    data = dataset()
    report = EvaluationHarness(exact_match(), **settings).evaluate(adding, data)
    assert data[0].inputs == report.results[0].inputs == [QUESTION]
    asyncio.run(EvaluationHarness(exact_match(), **settings).aevaluate(adding_later, data))
    assert data[0].inputs == [QUESTION]


class Busy(Exception):
    status_code = 429


def test_a_second_try_starts_from_the_row_too() -> None:
    given: list[int] = []

    def flaky(messages: list[dict[str, Any]]) -> str:
        given.append(len(messages))
        adding(messages)
        if len(given) == 1:
            raise Busy("try again")
        return "Paris"

    retry = RetryPolicy(attempts=2, initial_backoff=0.0)
    assert EvaluationHarness(exact_match(), retry=retry).evaluate(flaky, dataset()).score == 1.0
    assert given == [1, 1]


def test_a_conversation_keeps_its_turns_and_what_was_said() -> None:
    given: list[Any] = []

    def editing(messages: list[dict[str, Any]]) -> str:
        given.append(deepcopy([m["content"] for m in messages]))
        messages[-1]["content"][0]["text"] = "changed"
        messages[0]["content"] = "changed"
        return "Paris"

    first, second = [{"type": "text", "text": "Capital?"}], [{"type": "text", "text": "Sure?"}]
    turns = [{"input": [dict(part)], "expected": "Paris"} for [part] in (first, second)]
    data = dataset("two turns", turns=turns)
    evaluate_agent(editing, data, metrics="exact_match")
    assert [turn["input"] for turn in data[0].turns or []] == [first, second]
    assert given == [[first], [first, "Paris", second]]


class Note:
    """A message object, such as the frameworks have."""

    def __init__(self, text: Any) -> None:
        self.text = text


class Connection(Note):
    """Something that cannot be copied, and that the agent needs itself."""

    def __init__(self) -> None:
        super().__init__("open")
        self.lock = threading.Lock()


def test_what_cannot_be_copied_is_shared_and_the_rest_is_not() -> None:
    connection = Connection()
    pool = Note(connection)  # tried first, and given up half-way through the connection
    inputs = {"pool": pool, "steps": [connection, {"n": [1]}], "notes": [Note("a")]}

    def agent(payload: dict[str, Any]) -> str:
        assert payload["pool"] is pool
        assert payload["steps"][0] is connection
        payload["steps"][1]["n"].append(2)
        payload["notes"][0].text = "changed"
        return "Paris"

    assert evaluate_agent(agent, dataset(inputs), metrics="exact_match").score == 1.0
    assert (inputs["steps"][1], inputs["notes"][0].text) == ({"n": [1]}, "a")


def test_a_copy_has_the_shape_of_what_it_copies() -> None:
    shared = [1]
    ring: dict[str, Any] = {"one": shared, "other": shared}
    ring["itself"] = ring
    copy = own_copy(ring)
    assert copy is not ring and copy["itself"] is copy
    assert copy["one"] is copy["other"] and copy["one"] is not shared
    deep: list[Any] = []
    for _ in range(5000):
        deep = [deep]
    assert own_copy(deep) is deep  # too deep to walk: passed on, as every row used to be
