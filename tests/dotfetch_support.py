"""Shared by the tests of the harness's dotfetch source.

:class:`FakeFetcher` stands in for a ``dotfetch.DotFetch``, and :func:`stand_in`
for the few names the harness takes from the ``dotfetch`` module, so most tests
run without it (as in CI's mutation job, which installs none). The tests against
the real library call :func:`require_dotfetch` first.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import re
from collections.abc import Callable
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


def dotfetch_available() -> bool:
    """Whether a dotfetch the harness works with (0.28 or later) is installed."""
    try:
        import dotfetch
    except ImportError:
        return False
    return hasattr(getattr(dotfetch, "DotFetch", None), "requires_confirmation")


def require_dotfetch() -> Any:
    """Skip the calling test unless a dotfetch the harness works with is installed."""
    dotfetch = pytest.importorskip("dotfetch")
    if not dotfetch_available():
        pytest.skip("needs dotfetch 0.28 or later (the dotfetch extra)")
    return dotfetch


def stand_in() -> ModuleType:
    """A module with the names the harness takes from ``dotfetch``."""
    module = ModuleType("dotfetch")
    for name in ("ConversationContext", "ToolCall", "ToolQuery"):
        setattr(module, name, SimpleNamespace)
    return module


@dataclasses.dataclass
class Definition:
    """Stands in for a ``dotfetch.ToolDefinition``."""

    name: str
    description: str
    fn: Callable[..., Any]
    namespace: str = "shop"
    parameters_schema: Any = dataclasses.field(
        default_factory=lambda: {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        }
    )
    source: str = "python_function"
    source_uri: str | None = None
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    requires_confirmation: bool = False


@dataclasses.dataclass
class Scored:
    tool: Definition
    final_score: float


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


class FakeFetcher:
    """Stands in for a ``dotfetch.DotFetch``, recording what it is asked.

    A tool or skill scores the share of the query's words its description
    holds. ``confirm`` holds the glob patterns of its security policy.
    """

    def __init__(
        self,
        *tools: Definition,
        skills: tuple[Any, ...] = (),
        confirm: tuple[str, ...] = (),
        backend: str = "semantic",
        fallback_reason: str | None = None,
    ):
        self.tools = list(tools)
        self.skills = list(skills)
        self.confirm = confirm
        self.backend = backend
        self.fallback_reason = fallback_reason
        self.queries: list[Any] = []
        self.skill_queries: list[tuple[str, int]] = []
        self.calls: list[Any] = []
        self.syncs = 0

    async def retrieve(self, query: Any) -> Any:
        self.queries.append(query)
        asked = words(query.context.query)
        scored = [
            Scored(each, len(asked & words(each.description)) / max(len(asked), 1))
            for each in self.tools
            if query.namespaces is None or each.namespace in query.namespaces
        ]
        fits = [each for each in scored if each.final_score > query.score_threshold]
        fits.sort(key=lambda each: -each.final_score)
        return SimpleNamespace(
            tools=fits[: query.limit],
            backend=self.backend,
            selector_fallback=self.fallback_reason is not None,
            selector_fallback_reason=self.fallback_reason,
        )

    def requires_confirmation(self, tool: Definition) -> bool:
        return tool.requires_confirmation or any(
            fnmatch.fnmatch(tool.name, pattern) for pattern in self.confirm
        )

    async def ensure_synced(self) -> None:
        self.syncs += 1

    def list_tools_sync(self) -> list[Definition]:
        return list(self.tools)

    async def execute(self, call: Any) -> Any:
        self.calls.append(call)
        (tool,) = [
            each
            for each in self.tools
            if (each.namespace, each.name) == (call.namespace, call.tool_name)
        ]
        if call.require_confirmation is not False and self.requires_confirmation(tool):
            return outcome("pending_confirmation")
        try:
            return outcome("success", tool.fn(**call.arguments))
        except Exception as exc:
            return outcome("failure", error=str(exc), error_type=type(exc).__name__)

    async def retrieve_skills(self, query: str, limit: int) -> list[Any]:
        self.skill_queries.append((query, limit))
        asked = words(query)
        scored = [
            SimpleNamespace(skill=each, score=len(asked & words(each.description)) / len(asked))
            for each in self.skills
        ]
        fits = [each for each in scored if each.score > 0]
        return sorted(fits, key=lambda each: -each.score)[:limit]

    async def list_skills(self, namespace: str, limit: int, offset: int) -> list[Any]:
        held = [each for each in self.skills if each.namespace == namespace]
        return held[offset : offset + limit]

    @property
    def ran(self) -> list[tuple[str, bool | None]]:
        """Each call given to ``execute``, with what it said of confirmation."""
        return [(call.tool_name, call.require_confirmation) for call in self.calls]


def outcome(
    status: str, result: Any = None, *, error: str | None = None, error_type: str | None = None
) -> SimpleNamespace:
    return SimpleNamespace(status=status, result=result, error=error, error_type=error_type)


def skill(name: str, description: str, content: str, namespace: str = "shop") -> SimpleNamespace:
    return SimpleNamespace(name=name, description=description, content=content, namespace=namespace)
