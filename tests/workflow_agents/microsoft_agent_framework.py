from agent_framework import Agent

from examples.microsoft_agent_framework._offline import offline_client


def build():
    client = offline_client(lambda messages, options: options["instructions"])
    return Agent(client, name="editor", instructions="draft"), None, ".instructions"
