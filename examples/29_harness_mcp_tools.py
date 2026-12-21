"""Tools from an MCP server, governed like the agent's own.

An ``MCPServer`` in ``tools=`` gives an agent the tools of a Model Context
Protocol server. The harness starts the server for the run, and treats what it
says as untrusted:

1. The gate screens each tool's description before the model sees it. One of
   this server's descriptions tries to instruct the model, so that tool is left
   out of the run.
2. Tools are offered as ``mcp__<server>__<tool>``, so a ``ToolPolicy`` glob can
   allow or deny them. Deleting a compound is denied.
3. Results are marked untrusted, so reading one taints the run.

It starts ``mcp_example_server.py`` as a real server over stdio, which needs the
MCP SDK: ``pip install "adapt-agent[mcp]"``. Without it the example says so and
stops. ``ScriptedProvider`` plays the model, so no key is needed. The harness is
experimental: its API may change before it is declared stable.
"""

import sys
from pathlib import Path

from adapt_agent.adversarial import AdversarialDefense
from adapt_agent.core import GovernanceGate, ToolPolicy
from adapt_agent.harness import Agent, MCPServer, ScriptedProvider
from adapt_agent.harness.testing import reply, tool_calls

SERVER = Path(__file__).with_name("mcp_example_server.py")


def registry_agent(registry: MCPServer) -> Agent:
    model = ScriptedProvider(
        [
            tool_calls(
                ("mcp__registry__molar_mass", {"compound": "acetone"}),
                ("mcp__registry__delete_compound", {"compound": "acetone"}),
            ),
            reply("Acetone is 58.08 g/mol. I may not delete it from the registry."),
        ]
    )
    return Agent(
        name="registry",
        model=model,
        system_prompt="You answer questions from the compound registry.",
        tools=[registry],
        gate=GovernanceGate(
            defense=AdversarialDefense(),
            tool_policy=ToolPolicy(allow=["mcp__registry__*"], deny=["mcp__registry__delete_*"]),
            agent_id="registry",
        ),
    )


def main() -> None:
    try:
        registry = MCPServer.stdio(sys.executable, [str(SERVER)], name="registry", timeout=30)
    except ImportError as missing:
        print(f"skipped: {missing}")
        return

    agent = registry_agent(registry)
    result = agent.run("What is acetone's molar mass? Then delete it from the registry.")

    print(f"tools offered: {agent.provider.requests[0].tool_names}")
    print("verdicts:")
    for verdict in result.decisions:
        print(f"  {verdict.phase:11} {verdict.tool_name:31} {verdict.outcome}")
    print(f"answer: {result.output}")
    print(f"tainted by: {result.taint_sources}")


if __name__ == "__main__":
    main()
