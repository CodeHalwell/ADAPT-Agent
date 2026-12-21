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
def clean_context(monkeypatch):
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


def make_observer(**bridge_kwargs) -> tuple[AgentObserver, _Collector, object]:
    provider = sdk_trace.TracerProvider()
    collector = _Collector()
    provider.add_span_processor(collector)
    tracer = provider.get_tracer("test")
    bridge = OTelBridge(tracer, **bridge_kwargs)
    return AgentObserver(otel=bridge), collector, tracer


def current_is_live() -> bool:
    current = otel_trace.get_current_span()
    return current.is_recording() or not current.get_span_context().is_valid


# -- exception text ------------------------------------------------------------


def test_describe_error_keeps_library_messages_and_drops_foreign_ones():
    assert describe_error(KeyError("sk-live-0123456789abcdef")) == "KeyError"
    assert describe_error(RuntimeError("prompt was: my SSN is 078-05-1120")) == "RuntimeError"
    blocked = SecurityBlockedError("Input blocked", threats=["firewall", "policy:no_pii"])
    assert describe_error(blocked) == "SecurityBlockedError: firewall, policy:no_pii"
    assert describe_error(SecurityBlockedError("no threats given")) == "SecurityBlockedError"
    many = SecurityBlockedError("x", threats=[f"policy:rule_{n}" for n in range(60)])
    assert len(describe_error(many, limit=50)) == 50


def test_describe_error_does_not_export_what_the_model_or_a_provider_wrote():
    """The library's own errors quote content too: a tool name, a provider's reply."""
    from adapt_agent.core.governance import GovernanceGate, ToolPolicy
    from adapt_agent.exceptions import (
        FatalEvaluationError,
        IncompleteEvaluationError,
        MissingDependencyError,
    )

    name = "read; the customer's SSN is 123-45-6789"
    gate = GovernanceGate(tool_policy=ToolPolicy(allow=["read_file"]))
    with pytest.raises(SecurityBlockedError) as refused:
        gate.review_tool_call(name, {})
    described = describe_error(refused.value)
    assert described == "SecurityBlockedError: tool:not_allowed"
    assert "123-45-6789" in str(refused.value)  # which is why the message is not used

    fatal = FatalEvaluationError("judge failed (BadRequestError: prompt was 'patient John Doe')")
    assert describe_error(fatal) == "FatalEvaluationError"
    assert describe_error(IncompleteEvaluationError("row 3: Bearer sk-live-abc")) == (
        "IncompleteEvaluationError"
    )
    odd = SecurityBlockedError("x", threats=["firewall", "free text with spaces", 7, "firewall"])
    assert describe_error(odd) == "SecurityBlockedError: firewall, other"
    assert "pip install" in describe_error(MissingDependencyError("opentelemetry-api", "otel"))


def test_a_foreign_exceptions_message_is_not_stored_or_exported_by_default():
    observer, collector, _ = make_observer()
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
    assert trace["result"] == "SecurityBlockedError: firewall"
    assert trace["threats"] == ["firewall"]


# -- the current span ----------------------------------------------------------


def test_an_ended_trace_is_not_left_as_the_current_span():
    observer, _, _ = make_observer()
    observer.start_trace("t", "agent", "op")
    assert otel_trace.get_current_span().is_recording()
    observer.end_trace("t")
    assert not otel_trace.get_current_span().get_span_context().is_valid


def test_traces_ended_out_of_order_are_all_unwound():
    """Outer ended first: it could not be detached then, and never was."""
    observer, _, _ = make_observer()
    observer.start_trace("outer", "agent", "op")
    observer.start_trace("inner", "agent", "op")
    observer.end_trace("outer")
    observer.end_trace("inner")
    assert not otel_trace.get_current_span().get_span_context().is_valid


def framework_span_parent(tracer, collector) -> object:
    """Open a span the way a framework does -- not through the bridge -- and return its parent."""
    with tracer.start_as_current_span("framework"):
        pass
    return collector.ended[-1].parent


def test_a_span_opened_inside_a_trace_is_its_child():
    observer, collector, tracer = make_observer()
    observer.start_trace("t", "agent", "op")
    parent = framework_span_parent(tracer, collector)
    observer.end_trace("t")
    assert parent is not None
    assert parent.span_id == collector.ended[-1].context.span_id


def test_an_ended_trace_left_current_elsewhere_is_never_a_parent():
    """Ended in another thread, and the starting context never calls the bridge again.

    The span cannot be taken off a context the bridge is not running in. It
    used to stay there, and every span the framework opened afterwards became
    a child of a trace that had finished.
    """
    observer, collector, tracer = make_observer()
    observer.start_trace("a", "agent", "op")
    worker = threading.Thread(target=observer.end_trace, args=("a",))
    worker.start()
    worker.join()
    assert framework_span_parent(tracer, collector) is None
    assert not otel_trace.get_current_span().get_span_context().is_valid
    assert not otel_trace.get_current_span().is_recording()


def test_a_nested_trace_ended_elsewhere_hands_its_children_to_the_enclosing_trace():
    observer, collector, tracer = make_observer()
    observer.start_trace("outer", "agent", "op")
    outer_id = otel_trace.get_current_span().get_span_context().span_id
    observer.start_trace("inner", "agent", "op")
    worker = threading.Thread(target=observer.end_trace, args=("inner",))
    worker.start()
    worker.join()
    parent = framework_span_parent(tracer, collector)
    assert parent is not None and parent.span_id == outer_id
    observer.end_trace("outer")
    assert not otel_trace.get_current_span().get_span_context().is_valid


def test_a_trace_ended_inside_a_context_copy_logs_nothing_and_leaves_nothing(caplog):
    """``copy_context().run`` and loop callbacks: same thread, another context."""
    import contextvars

    observer, collector, tracer = make_observer()
    with caplog.at_level("ERROR"):
        observer.start_trace("a", "agent", "op")
        contextvars.copy_context().run(observer.end_trace, "a")
        assert framework_span_parent(tracer, collector) is None
        observer.start_trace("b", "agent", "op")
        observer.end_trace("b")
    assert "detach" not in caplog.text.lower()
    assert collector.ended[-1].parent is None
    assert not otel_trace.get_current_span().get_span_context().is_valid


def test_interleaved_asyncio_tasks_each_keep_their_own_trace():
    import asyncio

    observer, collector, tracer = make_observer()
    mine: dict[str, int] = {}
    after: dict[str, bool] = {}

    async def run(name: str, pause: float) -> None:
        observer.start_trace(name, "agent", "op")
        mine[name] = otel_trace.get_current_span().get_span_context().span_id
        await asyncio.sleep(pause)
        assert otel_trace.get_current_span().get_span_context().span_id == mine[name]
        with tracer.start_as_current_span(f"{name}.child"):
            await asyncio.sleep(pause)
        observer.end_trace(name)
        after[name] = otel_trace.get_current_span().get_span_context().is_valid

    async def main() -> None:
        await asyncio.gather(*(run(f"t{n}", 0.01 * (3 - n)) for n in range(3)))

    asyncio.run(main())
    assert after == {"t0": False, "t1": False, "t2": False}
    assert len(set(mine.values())) == 3
    children = {span.name: span.parent.span_id for span in collector.ended if span.parent}
    assert children == {f"{name}.child": span_id for name, span_id in mine.items()}
    assert sum(span.parent is None for span in collector.ended) == 3


def test_a_trace_started_in_one_task_and_ended_in_another():
    import asyncio

    observer, collector, tracer = make_observer()

    async def main() -> None:
        observer.start_trace("a", "agent", "op")
        await asyncio.create_task(asyncio.to_thread(observer.end_trace, "a"))
        assert framework_span_parent(tracer, collector) is None
        observer.start_trace("b", "agent", "op")
        observer.end_trace("b")
        assert collector.ended[-1].parent is None

    asyncio.run(main())


def test_other_context_values_survive_a_trace_that_ends_out_of_place():
    from opentelemetry import baggage
    from opentelemetry import context as otel_context

    observer, _, _ = make_observer()
    observer.start_trace("a", "agent", "op")
    otel_context.attach(baggage.set_baggage("tenant", "acme"))
    observer.end_trace("a")
    assert baggage.get_baggage("tenant") == "acme"
    assert not otel_trace.get_current_span().get_span_context().is_valid


def test_nested_traces_on_a_no_op_provider_restore_the_context_exactly():
    """With only the API installed every span is the same ``INVALID_SPAN`` object."""
    from opentelemetry import context as otel_context

    bridge = OTelBridge(tracer_provider=otel_trace.NoOpTracerProvider())
    base = otel_context.get_current()
    outer = bridge.start("outer", {})
    inner = bridge.start("inner", {})
    bridge.end(inner, {})
    bridge.end(outer, {})
    assert otel_context.get_current() is base
    for _ in range(3):
        bridge.end(bridge.start("again", {}), {})
    assert otel_context.get_current() is base


def test_the_current_span_still_reads_as_the_sdk_span_while_the_trace_runs():
    observer, _, _ = make_observer()
    observer.start_trace("t", "agent", "op")
    current = otel_trace.get_current_span()
    assert isinstance(current, otel_trace.Span)
    assert current.is_recording()
    current.set_attribute("framework.key", "v")
    current.add_event("framework.event")
    assert current.name  # an SDK-only attribute, read through
    observer.end_trace("t")


def test_a_trace_ended_in_another_thread_is_unwound_at_the_next_bridge_call():
    observer, collector, _ = make_observer()
    observer.start_trace("a", "agent", "op")
    worker = threading.Thread(target=observer.end_trace, args=("a",))
    worker.start()
    worker.join()

    observer.start_trace("b", "agent", "op")
    observer.end_trace("b")
    second = collector.ended[-1]
    assert second.parent is None, "the next trace was parented under a dead span"
    assert current_is_live()
    assert not otel_trace.get_current_span().get_span_context().is_valid


def test_the_worker_thread_does_not_detach_a_token_it_does_not_own(caplog):
    observer, _, _ = make_observer()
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
    observer, _, _ = make_observer(activate=False)
    observer.start_trace("t", "agent", "op")
    assert not otel_trace.get_current_span().get_span_context().is_valid
    observer.end_trace("t")


# -- provider name -------------------------------------------------------------


def test_the_provider_name_is_emitted_only_when_given():
    observer, collector, _ = make_observer()
    observer.start_trace("t", "agent", "op")
    observer.end_trace("t")
    assert GEN_AI_PROVIDER_NAME not in collector.ended[0].attributes

    observer, collector, _ = make_observer(provider_name="openai")
    observer.start_trace("t", "agent", "op")
    with observer.tool_span("agent", "search"):
        pass
    observer.end_trace("t")
    by_op = {span.attributes["gen_ai.operation.name"]: span for span in collector.ended}
    assert by_op["invoke_agent"].attributes[GEN_AI_PROVIDER_NAME] == "openai"
    assert GEN_AI_PROVIDER_NAME not in by_op["execute_tool"].attributes
