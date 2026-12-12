from types import SimpleNamespace

from adapt_agent.optimization import OptimizableAgent
from adapt_agent.optimization.introspection import introspect


def bindings(root, field):
    params = introspect(root)
    assert len(params) == len({p.name for p in params})
    target = OptimizableAgent.from_agent(root, runner=str)
    assert len(target.parameters) == len(params)
    return {p.name: p for p in params if p.name.endswith(f".{field}")}


def test_distinct_openai_targets_and_wrappers_with_a_shared_tool_and_cycle():
    def agent(name, prompt):
        return SimpleNamespace(name=name, instructions=prompt, handoffs=[], tools=[])

    def wrapper(child):
        return SimpleNamespace(
            agent_name=child.name, tool_description=child.instructions, _agent_ref=lambda: child
        )

    root = agent("root", "route")
    first, second = agent("Desk Lead", "first"), agent("desk_lead", "second")
    a, b = wrapper(first), wrapper(second)
    root.handoffs = [a, b, second]
    root.tools = [SimpleNamespace(_agent_instance=first)]
    first.handoffs = [root, b]
    prompts = bindings(root, "instructions")
    assert [p.read() for p in prompts.values()] == ["route", "first", "second"]
    assert "desk_lead.instructions" in prompts
    descriptions = bindings(root, "tool_description")
    assert len(descriptions) == 2
    list(prompts.values())[-1].write("tuned")
    list(descriptions.values())[-1].write("delegate")
    assert (first.instructions, second.instructions) == ("first", "tuned")
    assert (a.tool_description, b.tool_description) == ("first", "delegate")
    assert list(bindings(root, "instructions")) == list(prompts)


def test_crew_roles_and_task_references_share_only_their_live_objects():
    llm = SimpleNamespace(model="offline")
    first = SimpleNamespace(role="Desk Lead", goal="first", llm=llm)
    second = SimpleNamespace(role="desk_lead", goal="second", llm=llm)
    task = SimpleNamespace(name="Write", description="report", agent=first)
    crew = SimpleNamespace(agents=[first, second, first], tasks=[task, task], kickoff=str)
    goals = bindings(crew, "goal")
    assert [p.read() for p in goals.values()] == ["first", "second"]
    goals["desk_lead.goal"].write("tuned")
    assert (first.goal, second.goal) == ("tuned", "second")
    assert len(bindings(crew, "description")) == len(bindings(crew, "model")) == 1


def test_google_sibling_and_parent_name_collisions_preserve_every_branch():
    def child(name, text, *children):
        return SimpleNamespace(name=name, instruction=text, sub_agents=list(children))

    shared = child("leaf", "leaf")
    left = child("Desk", "left", shared)
    right = child("DESK", "right", shared)
    root = child("Desk", "root", left, right, child("desk_2", "unique"))
    shared.sub_agents.append(root)
    prompts = bindings(root, "instruction")
    assert [p.read() for p in prompts.values()] == ["root", "left", "leaf", "right", "unique"]
    assert prompts["desk.desk_2.instruction"].read() == "unique"
    prompts["desk.desk.instruction"].write("edited")
    assert (root.instruction, left.instruction, right.instruction) == ("root", "edited", "right")


def test_claude_subagent_aliases_and_colliding_names():
    first = {"prompt": "draft"}
    second = {"prompt": "publish"}
    options = SimpleNamespace(
        system_prompt="route",
        allowed_tools=[],
        agents={"Desk Lead": first, "desk_lead": second, "alias": first},
    )
    prompts = bindings(options, "prompt")
    assert set(prompts) == {"desk_lead.prompt", "desk_lead_2.prompt"}
    prompts["desk_lead_2.prompt"].write("tuned")
    assert (first["prompt"], second["prompt"]) == ("draft", "tuned")
