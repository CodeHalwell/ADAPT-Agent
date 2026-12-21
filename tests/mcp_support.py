"""Shared by the tests that start a real MCP server."""

from __future__ import annotations

import importlib

import pytest


def mcp_available() -> bool:
    """Whether the MCP SDK the harness works with (version 2 or later) is installed."""
    try:
        return hasattr(importlib.import_module("mcp"), "Client")
    except ImportError:
        return False


def require_mcp() -> None:
    """Skip the calling test unless the MCP SDK the harness works with is installed.

    That is version 2 or later, as the ``mcp`` extra asks. Another package (CrewAI,
    say) can bring an older one into the environment; ``MCPServer`` then refuses
    with an ``ImportError`` that says so, which
    ``test_harness_mcp.py::test_an_mcp_sdk_older_than_version_2_is_refused_clearly``
    covers.
    """
    mcp = pytest.importorskip("mcp")
    if not hasattr(mcp, "Client"):
        pytest.skip("needs version 2 or later of the MCP SDK (the mcp extra)")
