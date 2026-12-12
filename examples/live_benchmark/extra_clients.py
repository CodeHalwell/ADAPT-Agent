"""Forward one native SDK model request to the shared benchmark transport."""

from adapt_agent.optimization import adk_runner, framework_runner, openai_agents_runner


def google_adk(role, instruction, call):
    from google.adk.agents import LlmAgent
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types

    def use_only_prompt(callback_context, llm_request):
        """Remove the internal agent identity ADK appends to the prompt."""
        llm_request.config.system_instruction = agent.instruction

    class LocalModel(BaseLlm):
        async def generate_content_async(self, llm_request, stream=False):
            (message,) = llm_request.contents
            (part,) = message.parts
            text = call(role, llm_request.config.system_instruction, part.text)
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))

    agent = LlmAgent(
        name=role,
        instruction=instruction,
        model=LocalModel(model="local"),
        before_model_callback=use_only_prompt,
    )
    return agent, adk_runner(agent)


def pydantic_ai(role, instruction, call):
    import pydantic_ai as sdk
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    sdk.BANNER_ENABLED = False

    async def respond(messages, info):
        (request,) = messages
        (user,) = request.parts
        text = call(role, request.instructions, user.content)
        return ModelResponse(parts=[TextPart(text)])

    agent = sdk.Agent(FunctionModel(respond), name=role, instructions=instruction, retries=0)
    return agent, framework_runner(agent)


def openai_agents(role, instruction, call):
    from agents import Agent, Model, ModelResponse, RunConfig, Usage
    from agents.testing import assistant_message

    class LocalModel(Model):
        async def get_response(self, system_instructions, input, *args, **kwargs):
            (user,) = input
            text = call(role, system_instructions, user["content"])
            return ModelResponse(output=[assistant_message(text)], usage=Usage(), response_id=None)

        def stream_response(self, *args, **kwargs):
            raise NotImplementedError("The benchmark uses non-streaming requests")

    agent = Agent(name=role, instructions=instruction, model=LocalModel())
    options = {"run_config": RunConfig(tracing_disabled=True), "max_turns": 1}
    return agent, openai_agents_runner(agent, run_kwargs=options)
