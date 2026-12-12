from agents import Agent, set_tracing_disabled
from agents.testing import ModelStep, ScriptedModel, assistant_message


def build():
    set_tracing_disabled(True)
    model = ScriptedModel()

    def respond(call):
        model.enqueue(ModelStep.respond(respond))
        return [assistant_message(call.system_instructions)]

    model.enqueue(ModelStep.respond(respond))
    return Agent(name="editor", instructions="draft", model=model), None, ".instructions"
