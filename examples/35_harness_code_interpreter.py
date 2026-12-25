"""The model writes Python, a sandbox runs it, and the gate checks what it calls.

Give a model a lookup tool and ask it about fifty bottles, and it makes fifty
calls, each answer read back into its context. With a ``CodeInterpreter`` it
writes a loop instead:

1. One ``run_code`` call looks up every bottle on the shelf and prints the two
   that matter. The model reads two lines, not fifty records.
2. A call the code makes is a tool call like any other. The policy denies
   ``dispose``, so it is refused inside the loop, whatever the code does about
   it, and a person is asked before each ``reorder``.
3. The sandbox has no files and no network, and code that never ends is stopped.

It needs Monty: ``pip install "adapt-agent[monty]"``. Without it the example says
so and stops. ``ScriptedProvider`` plays the model, so no key is needed, and it
prints the same thing every time. The harness is experimental: its API may
change before it is declared stable.
"""

from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import Agent, CodeInterpreter, ScriptedProvider, tool
from adapt_agent.harness.testing import reply, tool_calls

#: Every bottle on the shelf: grams left, and months until it expires.
SHELF = {f"R-{n:03d}": {"grams": 40 + 7 * (n * 13 % 50), "months": n * 7 % 25} for n in range(50)}


@tool(read_only=True)
def bottles() -> list[str]:
    """The label of every bottle on the shelf."""
    return list(SHELF)


@tool(read_only=True)
def bottle(label: str) -> dict[str, int]:
    """What is left in a bottle.

    Args:
        label: The bottle's label, such as "R-007".

    Returns:
        The ``grams`` left, and the ``months`` until it expires.
    """
    return SHELF[label]


@tool
def reorder(label: str, grams: int) -> str:
    """Order more of what is in a bottle."""
    return f"ordered {grams} g for {label}"


@tool
def dispose(label: str) -> str:
    """Send a bottle for disposal."""
    raise RuntimeError("the policy denies this, so it never runs")


def approve(decision, call) -> bool:
    """The person asked: small orders only."""
    said = call.arguments["grams"] <= 100
    print(f"  asked: {call.name}({call.arguments}) -> {'yes' if said else 'no'}")
    return said


def ask(*code: str):
    """Run an agent whose model writes each piece of ``code`` in turn."""
    agent = Agent(
        name="stockroom",
        model=ScriptedProvider(
            [*(tool_calls(("run_code", {"code": c})) for c in code), reply("ok")]
        ),
        tools=[CodeInterpreter(tools=[bottles, bottle, reorder, dispose], max_seconds=0.5)],
        gate=GovernanceGate(tool_policy=ToolPolicy(deny=["dispose"], require_approval=["reorder"])),
        approve=approve,
    )
    return agent.run("Sort out the shelf")


def show(result, last: int = 0) -> None:
    """Print what the model was shown of each call, or only the ``last`` lines of it."""
    for message in result.messages:
        for answer in message.tool_results:
            print("\n".join(f"  | {line}" for line in answer.content.splitlines()[-last:]))


EXPIRED = """\
expired = [label for label in bottles() if bottle(label)["months"] == 0]
print(len(expired), "expired:", ", ".join(expired))"""

REPLACE = """\
for label in expired:
    grams = bottle(label)["grams"]
    for job in (lambda: reorder(label, grams), lambda: dispose(label)):
        try:
            print(job())
        except RuntimeError as error:
            print(error)"""


def main() -> None:
    try:
        CodeInterpreter()
    except ImportError as missing:
        print(f"skipped: {missing}")
        return
    print("== 1. One call to the model, many to the tools")
    result = ask(EXPIRED)
    show(result)
    called = result.trajectory.tool_names
    print(f"  turns: {result.trajectory.steps}, calls: {called.count('bottle')} to bottle")

    print("\n== 2. The gate checks every call the code makes")
    result = ask(EXPIRED, REPLACE)  # the second piece of code still has the first one's variables
    show(result)
    for verdict in result.decisions:
        if verdict.phase == "call" and verdict.tool_name in ("reorder", "dispose"):
            print(f"  {verdict.tool_name} {verdict.outcome}")

    print("\n== 3. The sandbox has a way out only through its tools")
    show(ask("open('/etc/passwd').read()", "while True:\n    pass"), last=1)


if __name__ == "__main__":
    main()
