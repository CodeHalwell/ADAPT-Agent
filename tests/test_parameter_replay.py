import pytest

from adapt_agent.exceptions import ConfigApplyError, ParameterWriteError
from adapt_agent.optimization import Parameter, ParameterKind, SearchSpace


def test_apply_rolls_back_a_setter_that_mutates_before_raising():
    tools = ["lookup"]
    prompt = Parameter("prompt", ParameterKind.PROMPT, value="old", setter=lambda value: None)

    def change_tools(value):
        tools[:] = value
        if "unsupported" in tools:
            raise ValueError("unsupported tool")

    space = SearchSpace(
        [prompt, Parameter("tools", ParameterKind.TOOL, getter=lambda: tools, setter=change_tools)]
    )
    with pytest.raises(ParameterWriteError, match="unsupported tool"):
        space.apply({"prompt": "new", "tools": ["unsupported"]})
    assert space.snapshot() == {"prompt": "old", "tools": ["lookup"]}


@pytest.mark.parametrize("value", ["10.0", "0.5", True, False, None])
def test_strict_bounds_reject_non_numeric_settings_before_any_write(value):
    writes = []
    space = SearchSpace(
        [
            Parameter("prompt", ParameterKind.PROMPT, setter=writes.append),
            Parameter(
                "temperature", ParameterKind.HYPERPARAM, bounds=(0.0, 1.0), setter=writes.append
            ),
        ]
    )
    with pytest.raises(ConfigApplyError) as exc:
        space.apply({"prompt": "new", "temperature": value})
    assert exc.value.out_of_bounds == {"temperature": value}
    assert not writes
