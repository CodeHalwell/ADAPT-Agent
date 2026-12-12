"""Drive a CrewAI agent or a Claude SDK query with the same local model callback."""

import json
import os

from adapt_agent.optimization import claude_agent_runner, framework_runner


def crewai(role, instruction, call):
    os.environ.update(
        CREWAI_DISABLE_TELEMETRY="true",
        OTEL_SDK_DISABLED="true",
        CREWAI_TRACING_ENABLED="false",
        CREWAI_TESTING="true",
    )
    from crewai import Agent, BaseLLM

    class LocalModel(BaseLLM):
        def call(self, messages, *, from_agent, **kwargs):
            goal = from_agent.goal
            if goal not in messages[0]["content"]:
                raise ValueError("CrewAI did not render the current goal")
            # Older LiteAgent versions send the goal in a separate system message.
            prompt = messages[-1]["content"].removeprefix(f"Goal: {goal}\n")
            question = json.loads(prompt)
            answer = call(role, goal, question)
            return f"Thought: done\nFinal Answer: {answer}"

    agent = Agent(
        role=role,
        goal=instruction,
        backstory="Local benchmark participant.",
        llm=LocalModel(model="local"),
        system_template="Goal: {goal}",
        prompt_template="{input}",
        max_retry_limit=0,
    )

    def encode(text):
        # Preserve whitespace and literal CrewAI placeholders through prompt rendering.
        return json.dumps(text).replace("{", r"\u007b")

    return agent, framework_runner(agent, input_adapter=encode)


def claude_agent(role, instruction, call):
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage

    async def query(*, prompt, options):
        yield ResultMessage(
            subtype="success",
            duration_ms=0,
            duration_api_ms=0,
            is_error=False,
            num_turns=1,
            session_id="local",
            result=call(role, options.system_prompt, prompt),
        )

    options = ClaudeAgentOptions(system_prompt=instruction)
    return options, claude_agent_runner(options, query_fn=query)
