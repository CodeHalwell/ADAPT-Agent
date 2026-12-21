"""Typed answers, and dependencies the model never sees.

A stock-room assistant on ADAPT-Agent's harness fills in an order form. It
shows three things most real agents need:

1. **Dependencies.** The stock room and the signed-in chemist are passed to the
   run as ``deps=``. A tool reads them through its ``RunContext`` parameter,
   which is left out of the schema the model is shown.
2. **A typed answer.** With ``output_type=OrderForm`` the run ends with an
   ``OrderForm`` object in ``result.data``, not text to parse.
3. **Validation with a second chance.** A validator that raises ``RetryOutput``
   sends its reason back to the model, which tries again. When the retries run
   out the run stops with ``stop_reason="invalid_output"`` and no data, so a
   form that breaks a rule is never handed on.

``ScriptedProvider`` plays the model, so the example needs no key and prints
the same thing every time. The harness is experimental: its API may change
before it is declared stable.
"""

from dataclasses import dataclass

from adapt_agent.harness import Agent, RetryOutput, RunContext, ScriptedProvider, tool
from adapt_agent.harness.testing import tool_calls
from adapt_agent.optimization import evaluate_agent


@dataclass
class StockRoom:
    """What a run needs that the model must neither see nor choose."""

    chemist: str
    grams_in_stock: dict[str, float]
    storage_limit_grams: dict[str, float]


@dataclass
class OrderForm:
    """An order for the purchasing team."""

    chemical: str
    grams: float
    reason: str


@tool
def check_stock(ctx: RunContext[StockRoom], chemical: str) -> str:
    """How much of a chemical is in the stock room. Call this before ordering any.

    Args:
        chemical: The chemical's name, in lower case.
    """
    return f"{ctx.deps.grams_in_stock.get(chemical, 0):g} g of {chemical} in stock"


def who_is_asking(ctx: RunContext[StockRoom]) -> str:
    return f"The chemist asking is {ctx.deps.chemist}."


def within_storage_limit(ctx: RunContext[StockRoom], order: OrderForm) -> None:
    in_stock = ctx.deps.grams_in_stock.get(order.chemical, 0)
    space = ctx.deps.storage_limit_grams[order.chemical] - in_stock
    if order.grams > space:
        raise RetryOutput(f"there is room for {space:g} g more of {order.chemical}")


def stock_room_agent(model: ScriptedProvider) -> Agent:
    return Agent(
        name="stock_room",
        model=model,
        system_prompt="You fill in order forms for a chemistry lab.",
        instructions=who_is_asking,
        tools=[check_stock],
        output_type=OrderForm,
        output_validators=[within_storage_limit],
        output_retries=1,
    )


def order(grams: float):
    """A model turn that answers with an order form."""
    form = {"chemical": "sodium chloride", "grams": grams, "reason": "buffer preparation"}
    return tool_calls(("final_result", form))


def check_then_order(*attempts: float) -> ScriptedProvider:
    """A model that checks the stock, then tries an order of each size in turn."""
    return ScriptedProvider(
        [
            tool_calls(("check_stock", {"chemical": "sodium chloride"})),
            *(order(grams) for grams in attempts),
        ]
    )


def lab() -> StockRoom:
    return StockRoom(
        chemist="Priya",
        grams_in_stock={"sodium chloride": 200},
        storage_limit_grams={"sodium chloride": 1000},
    )


REQUEST = "We're low on sodium chloride for the buffers. Please order some more."


def a_form_put_right() -> None:
    print("== 1. A typed answer, corrected by a validator ==")
    model = check_then_order(2000, 800)
    result = stock_room_agent(model).run(REQUEST, deps=lab())

    first, second, third = model.requests
    schema = next(spec for spec in first.tools if spec.name == "check_stock").input_schema
    print(f"arguments the model may set: {list(schema['properties'])}")
    print(f"system prompt ends: {first.system.splitlines()[-1]}")
    print(f"the tool said: {second.messages[-1].tool_results[0].content}")
    print(f"the first form was refused: {third.messages[-1].tool_results[0].content}")
    print(f"the answer: {result.data}")


def a_form_never_right() -> None:
    print("\n== 2. No acceptable answer ==")
    result = stock_room_agent(check_then_order(2000, 1500)).run(REQUEST, deps=lab())
    print(f"stopped: {result.stop_reason}, data: {result.data}")


def scored_like_any_agent() -> None:
    print("\n== 3. The same agent, scored field by field ==")
    rows = [{"input": REQUEST, "expected": {"chemical": "sodium chloride", "grams": 800}}]
    report = evaluate_agent(
        stock_room_agent(check_then_order(800)), rows, metrics="json_subset", deps=lab()
    )
    print(f"json_subset: {report.score:.2f}")


if __name__ == "__main__":
    a_form_put_right()
    a_form_never_right()
    scored_like_any_agent()
