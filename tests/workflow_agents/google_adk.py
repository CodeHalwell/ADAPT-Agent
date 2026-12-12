from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types


class EchoInstruction(BaseLlm):
    async def generate_content_async(self, llm_request, stream=False):
        instruction = llm_request.config.system_instruction.splitlines()[0]
        content = types.Content(role="model", parts=[types.Part(text=instruction)])
        yield LlmResponse(content=content)


def build():
    agent = LlmAgent(name="editor", instruction="draft", model=EchoInstruction(model="offline"))
    return agent, None, ".instruction"
