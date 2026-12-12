"""A LangChain runnable that is not a graph keeps its own input.

The LangGraph detector also accepts LCEL chains, chat models and
``RunnableLambda`` (they share ``invoke`` and ``get_graph``), which is what
lets their prompts and models be tuned. Wrapping a plain dataset input as
``{"messages": [...]}`` is for compiled graphs only: applied to a chain it
raised ``KeyError`` on the prompt's variables, to a chat model "Invalid input
type dict", and to ``RunnableLambda(str.upper)`` an ``AttributeError`` -- each
a zero-scored row in an evaluation.
"""

import pytest

from adapt_agent.optimization import AgentWorkflow, OptimizableAgent, framework_runner, wrap
from adapt_agent.optimization.introspection import detect
from adapt_agent.optimization.introspection.langgraph import is_compiled_graph


class Chain:
    """Shaped like an LCEL runnable: ``invoke`` and ``get_graph``, no graph class."""

    def invoke(self, value, config=None):
        return value.upper()

    def get_graph(self):
        return None


# Shaped like a compiled graph: LangGraph's base class, matched by name.
Pregel = type("Pregel", (), {"__module__": "langgraph.pregel.main"})


class Graph(Pregel):
    checkpointer = None

    def invoke(self, value, config=None):
        return value

    def get_graph(self):
        return None


def test_the_fakes_are_detected_as_langgraph():
    assert detect(Chain()) == detect(Graph()) == "langgraph"
    assert is_compiled_graph(Graph()) and not is_compiled_graph(Chain())


@pytest.mark.parametrize(
    "build",
    [
        lambda chain: OptimizableAgent.from_agent(chain).run,
        lambda chain: wrap(chain).run,
        lambda chain: OptimizableAgent.from_components({"chain": chain}).run,
        lambda chain: framework_runner(chain),
        lambda chain: AgentWorkflow({"chain": chain}).sequence("chain").run,
    ],
)
def test_a_runnable_receives_the_input_unchanged(build):
    assert build(Chain())("hello") == "HELLO"


def test_a_compiled_graph_still_receives_message_state():
    state = OptimizableAgent.from_agent(Graph()).run("hello")
    assert state == {"messages": [{"role": "user", "content": "hello"}]}


def test_real_langchain_runnables():
    runnables = pytest.importorskip("langchain_core.runnables")
    prompts = pytest.importorskip("langchain_core.prompts")

    upper = runnables.RunnableLambda(str.upper)
    assert OptimizableAgent.from_agent(upper).run("hello") == "HELLO"

    chain = prompts.ChatPromptTemplate.from_template("Q: {question}") | runnables.RunnableLambda(
        lambda prompt: prompt.to_string()
    )
    assert OptimizableAgent.from_agent(chain).run("hello") == "Human: Q: hello"


def test_real_compiled_graph_keeps_message_state():
    graph_module = pytest.importorskip("langgraph.graph")

    def reply(state):
        return {"messages": [("ai", f"saw {len(state['messages'])}")]}

    builder = graph_module.StateGraph(graph_module.MessagesState)
    builder.add_node("reply", reply)
    builder.add_edge(graph_module.START, "reply")
    graph = builder.compile()
    assert is_compiled_graph(graph)
    result = OptimizableAgent.from_agent(graph).run("hello")
    assert result["messages"][-1].content == "saw 1"
