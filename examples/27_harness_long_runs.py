"""Long runs: a conversation that outgrows the model, a budget, and a busy provider.

An agent reads a week of instrument logs. Three settings keep a run like that
within bounds:

1. ``context=Summarize(...)``: once the conversation passes a size, the model
   writes a summary and the run carries on from it. What it replaced is kept
   in ``result.summaries``, so nothing is lost from the record.
2. ``budget=Budget(...)``: a run that reaches its limit on tokens or cost stops
   with ``stop_reason="budget"``, and makes no further model or tool call. A
   model call is never cut off part-way, so the last one can go past the limit.
3. ``retry=`` and ``fallbacks=``: a rate limit or a busy server is tried again,
   then passed to the next provider. Any other error is raised at once.

``ScriptedProvider`` plays the models, so the example needs no key and prints
the same thing every time. The harness is experimental: its API may change
before it is declared stable.
"""

from adapt_agent.harness import Agent, Budget, ScriptedProvider, Summarize, tool
from adapt_agent.harness.testing import reply, tool_calls
from adapt_agent.optimization.pricing import set_model_prices
from adapt_agent.optimization.retry import RetryPolicy

QUESTION = "Did the spectrometer drift this week?"
DRIFT = {"Monday": 0.1, "Tuesday": 0.1, "Wednesday": 0.9}


@tool
def read_log(day: str) -> str:
    """The spectrometer's log for a day."""
    return f"{day}: drift {DRIFT[day]} nm. " + "Baseline check passed. " * 60


def read(day: str, usage: tuple[int, int] = (100, 10)):
    """A model turn that asks for one day's log."""
    return tool_calls(("read_log", {"day": day}), usage=usage)


class ServerBusy(ConnectionError):
    """What a provider's SDK raises when its servers are overloaded."""


def busy(request):
    raise ServerBusy("overloaded, try again shortly")


def a_conversation_that_is_summarised() -> None:
    print("== 1. Summarise when the conversation grows too long ==")
    model = ScriptedProvider(
        [
            read("Monday"),
            read("Tuesday"),
            reply("<summary>Asked: drift this week? Mon 0.1 nm, Tue 0.1 nm. Wed unread.</summary>"),
            read("Wednesday"),
            reply("Yes: it drifted 0.9 nm on Wednesday, against 0.1 nm on the other days."),
        ]
    )
    agent = Agent(model=model, tools=[read_log], context=Summarize(trigger_tokens=700))
    result = agent.run(QUESTION)

    summary = result.summaries[0]
    print(f"messages sent with each call: {[len(r.messages) for r in model.requests]}")
    print(f"the summary: {summary.text}")
    print(f"it stood in for {len(summary.replaced)} messages, all kept in the result")
    print(f"answer: {result.output}")


def a_run_that_reaches_its_budget() -> None:
    print("\n== 2. Stop at a budget ==")
    set_model_prices({"scripted": (1.00, 4.00)})
    model = ScriptedProvider(
        [
            read("Monday", usage=(20_000, 100)),
            read("Tuesday", usage=(45_000, 100)),
            reply("No answer is reached."),
        ]
    )
    agent = Agent(model=model, tools=[read_log], budget=Budget(cost=0.05))
    result = agent.run(QUESTION)

    print(f"stopped: {result.stop_reason} after {result.usage.calls} model calls")
    print(f"spent: ${result.cost_usd:.4f} of $0.05")
    print(f"the last call: {result.trajectory.tool_calls[-1].result}")


def a_provider_that_is_busy() -> None:
    print("\n== 3. Retry, then fall back ==")
    main = ScriptedProvider([busy, read("Wednesday"), busy, busy], model="main")
    spare = ScriptedProvider([reply("Yes, 0.9 nm on Wednesday.")], model="spare")
    agent = Agent(
        model=main,
        tools=[read_log],
        retry=RetryPolicy(attempts=2, initial_backoff=0.01),
        fallbacks=[spare],
    )
    result = agent.run(QUESTION)

    print(f"tries: {len(main.requests)} on main, {len(spare.requests)} on spare")
    print(f"answered by: {result.model} ({result.fallback_calls} fallback call)")
    print(f"answer: {result.output}")


if __name__ == "__main__":
    a_conversation_that_is_summarised()
    a_run_that_reaches_its_budget()
    a_provider_that_is_busy()
