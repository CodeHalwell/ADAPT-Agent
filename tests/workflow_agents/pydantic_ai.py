from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel


def respond(messages, info):
    text = next(m.instructions for m in messages if isinstance(m, ModelRequest) and m.instructions)
    return ModelResponse(parts=[TextPart(text)])


def build():
    agent = Agent(FunctionModel(respond), name="editor", instructions="draft")
    return agent, None, ".system_prompt"
