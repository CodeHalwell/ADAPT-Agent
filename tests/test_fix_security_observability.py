"""Regression tests for the 0.7.0 observability fixes."""

from __future__ import annotations

import threading

import pytest

from adapt_agent.exceptions import SecurityBlockedError
from adapt_agent.observability import AgentObserver, describe_error

otel_trace = pytest.importorskip("opentelemetry.trace")
sdk_trace = pytest.importorskip("opentelemetry.sdk.trace")

from adapt_agent.observability.otel import (  # noqa: E402
    GEN_AI_PROVIDER_NAME,
    OTelBridge,
)


@pytest.fixture(autouse=True)
def _clean_context(monkeypatch):
    """Each test starts with no current span and a working SDK.

    Earlier tests may leave a span current, and the CrewAI tests set
    ``OTEL_SDK_DISABLED`` for the process, which makes every provider built
    afterwards a no-op.
    """
    from opentelemetry import context as otel_context

    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)

    token = otel_context.attach(otel_context.Context())
    try:
        yield
    finally:
        otel_context.detach(token)


class _Collector(sdk_trace.SpanProcessor):
    def __init__(self) -> None:
        self.ended: list = []

    def on_end(self, span) -> None:
        self.ended.append(span)


def _observer(**bridge_kwargs) -> tuple[AgentObserver, _Collector, object]:
    provider = sdk_trace.TracerProvider()
    collector = _Collector()
    provider.add_span_processor(collector)
    tracer = provider.get_tracer("test")
    bridge = OTelBridge(tracer, **bridge_kwargs)
    return AgentObserver(otel=bridge), collector, tracer


def _current_is_live() -> bool:
    current = otel_trace.get_current_span()
    return current.is_recording() or not current.get_span_context().is_valid


# -- exception text ------------------------------------------------------------


def test_describe_error_keeps_library_messages_and_drops_foreign_ones():
    assert describe_error(KeyError("sk-live-0123456789abcdef")) == "KeyError"
    assert describe_error(RuntimeError("prompt was: my SSN is 078-05-1120")) == "RuntimeError"
    blocked = SecurityBlockedError("Input blocked", threats=["firewall"])
    assert describe_error(blocked).startswith("Input blocked")
    assert len(describe_error(SecurityBlockedError("x" * 500), limit=50)) == 50


def test_a_foreign_exceptions_message_is_not_stored_or_exported_by_default():
    observer, collector, _ = _observer()
    observer.start_trace("t", "agent", "op")
    observer.end_trace("t", status="error", error=RuntimeError("the prompt was: hunter2"))
    trace = observer.get_traces()[0]
    assert trace["result"] == "RuntimeError"
    assert trace["error_type"] == "RuntimeError"
    status = collector.ended[0].status
    assert "hunter2" not in (status.description or "")


def test_the_old_behaviour_is_an_explicit_choice():
    observer = AgentObserver(record_error_messages=True)
    observer.start_trace("t", "agent", "op")
    observer.end_trace("t", status="error", error=RuntimeError("disk full on /var"))
    assert observer.get_traces()[0]["result"] == "disk full on /var"


def test_a_blocked_run_still_says_why():
    observer = AgentObserver()
    observer.start_trace("t", "agent", "op")
    observer.end_trace(
        "t", status="blocked", error=SecurityBlockedError("Input blocked", threats=["firewall"])
    )
    trace = observer.get_traces()[0]
    assert trace["result"].startswith("Input blocked")
    assert trace["threats"] == ["firewall"]


# -- the current span ----------------------------------------------------------


def test_an_ended_trace_is_not_left_as_the_current_span():
    observer, _, _ = _observer()
    observer.start_trace("t", "agent", "op")
    assert otel_trace.get_current_span().is_recording()
    observer.end_trace("t")
    assert not otel_trace.get_current_span().get_span_context().is_valid


def test_traces_ended_out_of_order_are_all_unwound():
    """Outer ended first: it could not be detached then, and never was."""
    observer, _, _ = _observer()
    observer.start_trace("outer", "agent", "op")
    observer.start_trace("inner", "agent", "op")
    observer.end_trace("outer")
    observer.end_trace("inner")
    assert not otel_trace.get_current_span().get_span_context().is_valid


def test_a_trace_ended_in_another_thread_is_unwound_at_the_next_bridge_call():
    observer, collector, _ = _observer()
    observer.start_trace("a", "agent", "op")
    worker = threading.Thread(target=observer.end_trace, args=("a",))
    worker.start()
    worker.join()

    observer.start_trace("b", "agent", "op")
    observer.end_trace("b")
    second = collector.ended[-1]
    assert second.parent is None, "the next trace was parented under a dead span"
    assert _current_is_live()
    assert not otel_trace.get_current_span().get_span_context().is_valid


def test_the_worker_thread_does_not_detach_a_token_it_does_not_own(caplog):
    observer, _, _ = _observer()
    observer.start_trace("a", "agent", "op")
    worker = threading.Thread(target=observer.end_trace, args=("a",))
    with caplog.at_level("ERROR"):
        worker.start()
        worker.join()
    assert "detach" not in caplog.text.lower()
    assert observer.get_stats()["otel_errors"] == 0
    observer.start_trace("cleanup", "agent", "op")
    observer.end_trace("cleanup")


def test_activate_false_never_touches_the_context():
    observer, _, _ = _observer(activate=False)
    observer.start_trace("t", "agent", "op")
    assert not otel_trace.get_current_span().get_span_context().is_valid
    observer.end_trace("t")


# -- provider name -------------------------------------------------------------


def test_the_provider_name_is_emitted_only_when_given():
    observer, collector, _ = _observer()
    observer.start_trace("t", "agent", "op")
    observer.end_trace("t")
    assert GEN_AI_PROVIDER_NAME not in collector.ended[0].attributes

    observer, collector, _ = _observer(provider_name="openai")
    observer.start_trace("t", "agent", "op")
    with observer.tool_span("agent", "search"):
        pass
    observer.end_trace("t")
    by_op = {span.attributes["gen_ai.operation.name"]: span for span in collector.ended}
    assert by_op["invoke_agent"].attributes[GEN_AI_PROVIDER_NAME] == "openai"
    assert GEN_AI_PROVIDER_NAME not in by_op["execute_tool"].attributes
