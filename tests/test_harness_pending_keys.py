"""The keys that name waiting calls, nested ones included (PendingCall.key)."""

from __future__ import annotations

import pytest

from adapt_agent.harness import PendingCall
from adapt_agent.harness.result import APPROVAL, pending_key, split_key


def make_call(call_id: str = "call_1", path: tuple[str, ...] = ()) -> PendingCall:
    return PendingCall(id=call_id, name="refund", arguments={"amount": 5}, kind=APPROVAL, path=path)


def test_a_call_of_the_paused_run_is_named_by_its_id() -> None:
    call = make_call("toolu_01AbC")
    assert call.path == () and call.key == "toolu_01AbC"
    assert "path" not in call.to_dict()


def test_a_holding_run_adds_its_part_at_the_front() -> None:
    inner = make_call("call_9")
    in_child = inner.within("call_2")  # the parent's call that started the sub-agent
    in_step = in_child.within("writer")  # the composition step that ran the parent
    assert inner.path == () and in_child.path == ("call_2",)
    assert in_step.path == ("writer", "call_2") and in_step.id == "call_9"
    assert in_step.key == "writer/call_2/call_9"
    assert in_step.to_dict()["path"] == ["writer", "call_2"]


@pytest.mark.parametrize(
    ("path", "call_id"),
    [
        ((), "plain"),
        ((), "a/b"),
        (("a",), "b"),
        (("a/b",), "c"),
        (("a",), "b/c"),
        ((), "100%"),
        (("%2F",), "%25"),
        (("x", "y", "z"), "w"),
    ],
)
def test_a_key_splits_back_into_its_parts(path: tuple[str, ...], call_id: str) -> None:
    assert split_key(pending_key(path, call_id)) == (*path, call_id)


def test_two_different_calls_never_share_a_key() -> None:
    places = [((), "a/b"), (("a",), "b"), (("a/b",), "c"), (("a",), "b/c"), ((), "a%2Fb")]
    keys = {pending_key(path, call_id) for path, call_id in places}
    assert len(keys) == len(places)


@pytest.mark.parametrize("key", ["", "a//b", "/a", "a/", "a%2", "a%zz", "a%2f", None, 3])
def test_a_key_pending_key_could_not_have_made_is_refused(key: object) -> None:
    with pytest.raises(ValueError):
        split_key(key)  # type: ignore[arg-type]
