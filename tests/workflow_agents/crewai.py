import os

from adapt_agent.optimization import framework_runner

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_TESTING", "true")


def build_agent():
    from crewai import Agent, BaseLLM

    class EchoGoal(BaseLLM):
        def call(self, messages, *, from_agent, **kwargs):
            assert from_agent.goal in messages[0]["content"]
            return f"Thought: done\nFinal Answer: {from_agent.goal}"

    return Agent(role="editor", goal="draft", backstory="Editor.", llm=EchoGoal(model="offline"))


def build():
    from crewai import Crew, Task

    agent = build_agent()
    task = Task(description="Review {topic}", expected_output="One word", agent=agent)
    crew = Crew(agents=[agent], tasks=[task])
    run = framework_runner(crew, input_adapter=lambda text: {"topic": text})
    return crew, run, ".goal"
