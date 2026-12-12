"""Use native workflow builders where provided, or compose live SDK agents in ADAPT."""

from importlib import import_module

from adapt_agent.optimization import AgentWorkflow

from .tasks import BRANCHES

ADAPTERS = {
    "langgraph": "langgraph",
    "microsoft": "agent-framework-core",
    "openai-agents": "openai-agents",
    "pydantic-ai": "pydantic-ai",
    "google-adk": "google-adk",
    "crewai": "crewai",
    "claude-agent": "claude-agent-sdk",
}


def build(framework, task, call):
    if framework in ("langgraph", "microsoft"):
        module = "langgraph_adapter" if framework == "langgraph" else "microsoft"
        return import_module(f".{module}", __package__).build(task, call)
    module = ".team_clients" if framework in ("crewai", "claude-agent") else ".extra_clients"
    client = getattr(import_module(module, __package__), framework.replace("-", "_"))
    models, runners = {}, {}
    for role, prompt in task.prompts.items():
        models[role], runners[role] = client(role, prompt, call)
    return compose(task, models, runners)


def compose(task, models, runners):
    if task.shape in BRANCHES:
        return routed(task, models, runners)
    if task.shape == "group_chat":
        turns = {role: speaker(run) for role, run in runners.items()}
        return AgentWorkflow(models, runners=turns).group_chat(*models, max_turns=len(models))
    if task.shape == "fan_out":
        return AgentWorkflow(models, runners=runners).fan_out(*models, join=task.finish)
    if task.shape == "sequence":
        extract = runners["extract"]
        runners["extract"] = lambda q: task.message("verify", q, {"extract": extract(q)})
    return AgentWorkflow(models, runners=runners).sequence(*models)


def speaker(run):
    return lambda transcript: run(transcript.removeprefix("user: "))


def routed(task, models, runners):
    first = task.focus
    decide = runners[first]

    def select(question):
        name = task.route({first: decide(question)})
        return "invalid" if name == "invalid" else (name, question)

    def route(role, value):
        return value[0] if role == first and value != "invalid" else None

    runners[first] = select
    for name in BRANCHES[task.shape]:
        if task.shape == "graph":
            models[name] = lambda value: task.tool(*value)
        else:
            run = runners[name]
            runners[name] = lambda value, run=run: run(
                task.message(value[0], value[1], {first: value[0]})
            )
    return AgentWorkflow(models, runners=runners).graph(first, route, max_steps=2)
