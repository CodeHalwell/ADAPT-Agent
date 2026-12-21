#!/usr/bin/env python3
"""Check the house style that ruff and black do not cover.

Two rules, for every Python file under the given paths:

* a function's name starts with an underscore only when it is a method, defined
  directly in a class body (dunder names such as ``__getattr__`` are exempt);
* a comment is one line. Anything longer belongs in a docstring, or in code that
  says it for itself.

Usage::

    python scripts/check_conventions.py                 # adapt_agent, scripts, examples, tests
    python scripts/check_conventions.py adapt_agent/harness

Exit status is 1 if any file breaks a rule.
"""

from __future__ import annotations

import ast
import io
import sys
import tokenize
from collections.abc import Iterator
from pathlib import Path

DEFAULT_PATHS = ("adapt_agent", "scripts", "examples", "tests")


def is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def underscore_functions(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """Functions named ``_like_this`` that are not methods."""

    def visit(node: ast.AST, in_class: bool) -> Iterator[tuple[int, str]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if child.name.startswith("_") and not is_dunder(child.name) and not in_class:
                    yield child.lineno, child.name
                yield from visit(child, in_class=False)
            else:
                yield from visit(child, in_class=isinstance(child, ast.ClassDef))

    yield from visit(tree, in_class=False)


def comment_blocks(source: str) -> list[int]:
    """The first line of each run of two or more lines holding nothing but a comment."""
    lines = source.splitlines()
    comments = {
        token.start[0]
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
        and lines[token.start[0] - 1].lstrip().startswith("#")
        and not token.string.startswith("#!")
    }
    return sorted(line for line in comments if line + 1 in comments and line - 1 not in comments)


def check_file(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    problems = [
        f"{path}:{line}: function {name!r} starts with an underscore but is not a method"
        for line, name in underscore_functions(ast.parse(source, str(path)))
    ]
    problems += [
        f"{path}:{line}: comment runs over more than one line" for line in comment_blocks(source)
    ]
    return problems


def python_files(paths: list[str]) -> Iterator[Path]:
    for name in paths:
        path = Path(name)
        if path.is_file():
            yield path
        else:
            yield from sorted(p for p in path.rglob("*.py") if "__pycache__" not in p.parts)


def main(argv: list[str]) -> int:
    problems = [
        problem
        for path in python_files(argv or list(DEFAULT_PATHS))
        for problem in check_file(path)
    ]
    for problem in problems:
        print(problem)
    if problems:
        print(f"{len(problems)} problem(s)", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
