"""Bind benchmark roles to the live instructions on their SDK objects."""

from adapt_agent.optimization import OptimizableAgent, Parameter, ParameterKind

from .tasks import Task


def prompt_role(parameter: Parameter) -> str | None:
    """CrewAI edits the goal. Claude namespaces a generic agent by role."""
    if not parameter.optimizable or parameter.getter is None:
        return None
    if parameter.name.endswith((".role", ".backstory")):
        return None
    if parameter.component == "agent":
        return parameter.name.partition(".")[0]
    return parameter.component


def prompt_parameters(native: OptimizableAgent, task: Task) -> dict[str, Parameter]:
    """Resolve exactly one writable prompt per role, preserving task order."""
    matches: dict[str, list[Parameter]] = {role: [] for role in task.prompts}
    for parameter in native.parameters_of_kind(ParameterKind.PROMPT):
        role = prompt_role(parameter)
        if role is not None and role in matches and parameter.read() == task.prompts[role]:
            matches[role].append(parameter)

    result = {}
    for role, found in matches.items():
        if not found:
            raise ValueError(f"Missing live prompt matching role {role!r} and its instruction")
        if len(found) > 1:
            names = [parameter.name for parameter in found]
            raise ValueError(f"Ambiguous live prompt for role {role!r}: {names}")
        result[role] = found[0]
    return result
