"""The "what each binding governs" table in the docs is the one in the code."""

from __future__ import annotations

import pkgutil
import re
from pathlib import Path

import adapt_agent.integrations as integrations
from adapt_agent.integrations import _coverage

DOC = Path(__file__).resolve().parents[1] / "docs" / "integrations.md"
BLOCK = re.compile(r"<!-- coverage-table:start[^>]*-->\n(.*?)\n<!-- coverage-table:end -->", re.S)


def test_the_documented_table_is_the_generated_one() -> None:
    match = BLOCK.search(DOC.read_text(encoding="utf-8"))
    assert match, "docs/integrations.md has lost its coverage-table markers"
    assert match.group(1) == _coverage.render_markdown(), (
        "docs/integrations.md is out of date: paste the output of "
        "adapt_agent.integrations._coverage.render_markdown() between the markers"
    )


def test_every_binding_has_a_row_and_every_row_a_binding() -> None:
    bindings = {
        module.name
        for module in pkgutil.iter_modules(integrations.__path__)
        if not module.name.startswith("_")
    }
    assert set(_coverage.COVERAGE) == bindings


def test_every_row_answers_for_every_surface_and_says_why() -> None:
    surfaces = [key for key, _ in _coverage.SURFACES]
    for binding, (title, cells) in _coverage.COVERAGE.items():
        assert title and list(cells) == surfaces, binding
        for surface, (reach, note) in cells.items():
            assert reach in {"yes", "partial", "no"}, (binding, surface)
            # A limit or a gap with no explanation, or a table-breaking cell,
            # is not documentation.
            assert note.strip() and "|" not in note and "\n" not in note, (binding, surface)
