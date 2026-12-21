"""A few tools per run, chosen by dotfetch from a registry of many.

Offering a model sixty tools on every call costs tokens and makes it choose
badly. A ``DotFetchTools`` in ``tools=`` asks a dotfetch registry, at the start
of each run, for the few that fit the run's input:

1. The registry holds sixty back-office tools. Each run is offered four, named
   ``dotfetch__<namespace>__<tool>``.
2. The agent's gate checks the calls. Its ``ToolPolicy`` denies every
   ``delete_*`` tool with one glob, so a chosen tool may still not be run.
3. ``tools_offered`` scores the choice against a golden set: the share of the
   tools a row expects that the model was offered. Tuning
   ``backoffice.dotfetch.limit`` against it raises that share, and keeps the
   change only because the gain is significant.

It needs dotfetch: ``pip install "adapt-agent[dotfetch]"``. Without it the
example says so and stops. The tools are chosen by dotfetch's semantic search
with its built-in ``SimpleEmbedder``, which matches words, not meaning: it is
for tests and examples. ``ScriptedProvider`` plays the model. So nothing is
downloaded, no key is needed, and it prints the same thing every time. The
harness is experimental: its API may change before it is declared stable.
"""

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import Agent, DotFetchTools, ScriptedProvider
from adapt_agent.harness.testing import reply, tool_calls

#: What the back office keeps records of, by namespace.
RECORDS = {
    "shop": ["order", "customer", "voucher"],
    "stock": ["product", "supplier", "delivery"],
    "money": ["invoice", "refund", "budget"],
    "staff": ["employee", "shift", "holiday"],
}
#: What can be done with a record, and how a tool's description puts it.
ACTIONS = {
    "find": "Find one {record} by its number and show its status.",
    "list": "List each {record} from the last month.",
    "update": "Change the details of one {record}.",
    "export": "Export every {record} to a spreadsheet.",
    "delete": "Delete one {record} for good.",
}

#: What people ask, and the tools it takes to answer.
GOLDEN = {
    "Show the status of order 1042": ["shop__find_order"],
    "Export every product and every supplier": ["stock__export_product", "stock__export_supplier"],
    "List each order and voucher from last month": ["shop__list_order", "shop__list_voucher"],
    "Change the details of a shift and a holiday": ["staff__update_shift", "staff__update_holiday"],
    "Find invoice 77 and refund 12 by number": ["money__find_invoice", "money__find_refund"],
    "List each shift and holiday": ["staff__list_shift", "staff__list_holiday"],
    "Change the budget and the invoice": ["money__update_budget", "money__update_invoice"],
    "Export every order, customer and voucher": [
        "shop__export_order",
        "shop__export_customer",
        "shop__export_voucher",
    ],
    "Find product 3, its supplier and its delivery": [
        "stock__find_product",
        "stock__find_supplier",
        "stock__find_delivery",
    ],
}


def record_tool(action: str, about: str, record: str):
    """One back-office tool, as an application would write it by hand."""

    def tool(number: str = "") -> str:
        return f"{action} {record} {number}".strip() + ": done"

    tool.__name__ = f"{action}_{record}"
    tool.__doc__ = about.format(record=record)
    return tool


def back_office():
    """The registry of every tool the back office has."""
    from dotfetch import DotFetch
    from dotfetch.adapters.embedders import SimpleEmbedder

    fetcher = DotFetch(embedder=SimpleEmbedder(dimension=2048))
    for namespace, records in RECORDS.items():
        for record in records:
            for action, about in ACTIONS.items():
                fetcher.register(namespace=namespace)(record_tool(action, about, record))
    return fetcher


def build(tools: DotFetchTools, script) -> Agent:
    return Agent(
        name="backoffice",
        model=ScriptedProvider(script),
        system_prompt="You keep the back office's records.",
        tools=[tools],
        gate=GovernanceGate(tool_policy=ToolPolicy(deny=["dotfetch__*__delete_*"])),
    )


def answer(request):
    """The model of the runs whose choice of tools is all that matters."""
    return reply("Done.")


def main() -> None:
    try:
        fetcher = back_office()
    except ImportError:
        print('skipped: this example needs dotfetch: pip install "adapt-agent[dotfetch]"')
        return

    print("== 1. A few tools for each run ==")
    agent = build(DotFetchTools(fetcher, limit=4), answer)
    print(f"tools in the registry: {fetcher.tool_count}")
    for question in ("Show the status of order 1042", "Export every invoice"):
        print(question)
        (chosen,) = agent.run(question).retrieval
        for tool in chosen.offered:
            print(f"  {tool.score:.2f} {tool.name}")

    print("\n== 2. The gate decides ==")
    order = {"number": "1042"}
    calls = tool_calls(
        ("dotfetch__shop__find_order", order), ("dotfetch__shop__delete_order", order)
    )
    script = [calls, reply("Order 1042 is there, but I may not delete it.")]
    run = build(DotFetchTools(fetcher), script).run(
        "Find order 1042 by its number, then delete that order"
    )
    for verdict in run.decisions:
        print(f"  {verdict.phase:6} {verdict.tool_name:29} {verdict.outcome}")
    print(run.output)

    print("\n== 3. Tune how many are offered ==")
    rows = [
        {"input": question, "expected_tools": [f"dotfetch__{name}" for name in names]}
        for question, names in GOLDEN.items()
    ]
    agent = build(DotFetchTools(fetcher, limit=1), answer)
    report = agent.optimize(rows, metrics=["tools_offered"])
    print(f"kept: {report.best_config}")
    print(f"tools_offered: {report.result.baseline_score:.2f} -> {report.result.best_score:.2f}")


if __name__ == "__main__":
    main()
