from claude_agent_sdk import ClaudeAgentOptions, ResultMessage

from adapt_agent.optimization import claude_agent_runner


async def query(*, prompt, options):
    yield ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="offline",
        result=options.system_prompt,
    )


def build():
    options = ClaudeAgentOptions(system_prompt="draft")
    return options, claude_agent_runner(options, query_fn=query), ".system_prompt"
