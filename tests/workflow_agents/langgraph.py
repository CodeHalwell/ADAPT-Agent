from langgraph.graph import END, START, MessagesState, StateGraph


class Editor:
    system_prompt = "draft"

    def __call__(self, state):
        return {"messages": [{"role": "assistant", "content": self.system_prompt}]}


def build():
    builder = StateGraph(MessagesState)
    builder.add_node("editor", Editor())
    builder.add_edge(START, "editor")
    builder.add_edge("editor", END)
    return builder.compile(), None, ".system_prompt"
