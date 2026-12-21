"""Run each benchmark row on a fresh Microsoft workflow with live agents."""

import asyncio

import agent_framework as af

from adapt_agent.optimization import OptimizableAgent, framework_runner
from examples.microsoft_agent_framework._offline import last_user_text, offline_client, run_sync

Answers = dict[str, str]


def agent(role, instructions, call):
    def respond(messages, options):
        return call(role, options["instructions"], last_user_text(messages))

    return af.Agent(offline_client(respond), name=role, instructions=instructions)


def model(task, question, role, agent):
    run = framework_runner(agent)

    @af.executor(id=role)
    async def ask(answers: Answers, ctx: af.WorkflowContext[Answers]):
        user = task.message(role, question, dict(answers))
        reply = await asyncio.to_thread(run, user)
        await ctx.send_message(answers | {role: reply})

    return ask


def tool(task, question, name):
    @af.executor(id=name)
    async def lookup(answers: Answers, ctx: af.WorkflowContext[Answers]):
        await ctx.send_message(answers | {name: task.tool(name, question)})

    return lookup


def parallel(task, models):
    @af.executor
    async def fork(answers: Answers, ctx: af.WorkflowContext[Answers]):
        await ctx.send_message(answers)

    @af.executor
    async def join(results: list[Answers], ctx: af.WorkflowContext[None, str]):
        answers = {role: reply for result in results for role, reply in result.items()}
        await ctx.yield_output(task.finish({role: answers[role] for role in task.prompts}))

    builder = af.WorkflowBuilder(start_executor=fork, output_from=[join])
    return builder.add_fan_out_edges(fork, models).add_fan_in_edges(models, join).build()


def build_workflow(task, question, agents):
    models = [model(task, question, role, agent) for role, agent in agents.items()]
    if task.shape == "fan_out":
        return parallel(task, models)

    @af.executor
    async def finish(answers: Answers, ctx: af.WorkflowContext[None, str]):
        await ctx.yield_output(task.finish(answers))

    first, *branches = models
    builder = af.WorkflowBuilder(start_executor=first, output_from=[finish])
    if task.shape in ("single", "sequence", "group_chat"):
        return builder.add_chain([*models, finish]).build()
    if task.shape == "graph":
        branches = [tool(task, question, name) for name in ("orders", "accounts")]

    def select(answers, available):
        name = task.route(answers)
        return ["finish" if name == "invalid" else name]

    builder.add_multi_selection_edge_group(first, [*branches, finish], select)
    for branch in branches:
        builder.add_edge(branch, finish)
    return builder.build()


def build(task, call) -> OptimizableAgent:
    if task.shape not in ("single", "sequence", "group_chat", "fan_out", "graph", "hierarchy"):
        raise ValueError(f"Unknown benchmark shape {task.shape!r}")
    agents = {role: agent(role, prompt, call) for role, prompt in task.prompts.items()}

    def run(question: str) -> str:
        workflow = build_workflow(task, question, agents)
        (answer,) = run_sync(workflow.run({})).get_outputs()
        return answer

    return OptimizableAgent.from_components(agents, runner=run, name=task.shape)
