"""Cheap, offline guards that keep the documentation true to the code.

Every check here caught real drift once: snippets importing names that had been
renamed, guides linking to example files that no longer existed, install lines
naming extras ``pyproject.toml`` never defined, and model ids or framework
classes retired upstream still shown as the current way. None of them needs a
framework or a network: a snippet is parsed, not run, and an ``adapt_agent``
name is resolved by importing the (import-light) module and looking it up.
"""

from __future__ import annotations

import ast
import importlib
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

#: Every markdown page a user reads: the docs site, the README, and the
#: per-framework example READMEs (plus the examples index).
DOC_FILES: list[Path] = sorted(
    [
        *(ROOT / "docs").rglob("*.md"),
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "SECURITY.md",
        *(ROOT / "examples").glob("*/README.md"),
        ROOT / "examples" / "README.md",
    ]
)

#: Known failures in files another change is rewriting, keyed by
#: ``(check, relative path)``. Each is ``xfail(strict=False)`` so the suite
#: stays green until that rewrite lands -- then delete the entry.
KNOWN_FAILURES: dict[tuple[str, str], str] = {}

_FENCE = re.compile(r"^([ \t]*)(`{3,})[ \t]*([\w+-]*)[^\n]*\n(.*?)^\1\2[ \t]*$", re.M | re.S)
_LINK = re.compile(r"(?<!!)\[[^\]\n]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _param(check: str, path: Path) -> object:
    reason = KNOWN_FAILURES.get((check, _rel(path)))
    marks = [pytest.mark.xfail(reason=reason, strict=False)] if reason else []
    return pytest.param(path, id=_rel(path), marks=marks)


def _params(check: str) -> list[object]:
    return [_param(check, p) for p in DOC_FILES]


def _python_blocks(text: str) -> list[tuple[int, str]]:
    blocks = []
    for m in _FENCE.finditer(text):
        indent, lang, body = m.group(1), m.group(3).lower(), m.group(4)
        if lang not in ("python", "py"):
            continue
        if indent:
            body = "\n".join(
                ln[len(indent) :] if ln.startswith(indent) else ln for ln in body.splitlines()
            )
        blocks.append((text[: m.start()].count("\n") + 1, body))
    return blocks


def _prose(text: str) -> str:
    """The text with fenced code blocks blanked (line numbers preserved)."""
    return _FENCE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


@pytest.mark.parametrize("path", _params("compile"))
def test_python_snippets_compile(path: Path) -> None:
    problems = []
    for line, body in _python_blocks(path.read_text(encoding="utf-8")):
        try:
            ast.parse(body)
        except SyntaxError as exc:
            problems.append(f"line {line}: {exc.msg} (snippet line {exc.lineno})")
    assert not problems, f"{_rel(path)}: python snippets that do not parse: {problems}"


def _resolve(module: str, name: str | None) -> str | None:
    """None if ``module`` (and ``name`` on it) resolve, else what is missing."""
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:
        missing = getattr(exc, "name", None) or ""
        if not missing.startswith("adapt_agent"):
            return None  # an optional SDK the module needs at import time
        return f"module {module}"
    if name is None or name == "*" or hasattr(mod, name):
        return None
    try:
        importlib.import_module(f"{module}.{name}")
    except ImportError:
        return f"{module}.{name}"
    return None


@pytest.mark.parametrize("path", _params("imports"))
def test_adapt_agent_imports_in_snippets_resolve(path: Path) -> None:
    missing = []
    for line, body in _python_blocks(path.read_text(encoding="utf-8")):
        try:
            tree = ast.parse(body)
        except SyntaxError:
            continue  # reported by test_python_snippets_compile
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("adapt_agent"):
                for alias in node.names:
                    found = _resolve(node.module or "", alias.name)
                    if found:
                        missing.append(f"line {line}: {found}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("adapt_agent"):
                        found = _resolve(alias.name, None)
                        if found:
                            missing.append(f"line {line}: {found}")
    assert not missing, f"{_rel(path)}: snippets import names that do not exist: {missing}"


def _slug(heading: str) -> str:
    """The anchor MkDocs' ``toc`` extension (and GitHub) give a heading."""
    text = re.sub(r"`|\*|_(?=\W)|(?<=\W)_", "", heading.strip()).lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return re.sub(r"\s+", "-", text.strip())


def _anchors(path: Path) -> set[str]:
    prose = _prose(path.read_text(encoding="utf-8"))
    return {_slug(h) for h in re.findall(r"^#{1,6}\s+(.+?)\s*#*\s*$", prose, re.M)}


@pytest.mark.parametrize("path", _params("links"))
def test_relative_links_resolve(path: Path) -> None:
    broken = []
    prose = _prose(path.read_text(encoding="utf-8"))
    for target in _LINK.findall(prose):
        if re.match(r"[a-z][a-z0-9+.-]*:", target):  # http:, https:, mailto:, ...
            continue
        file_part, _, anchor = target.partition("#")
        dest = (path.parent / file_part).resolve() if file_part else path
        if not dest.exists():
            broken.append(target)
            continue
        if anchor and dest.suffix == ".md" and anchor not in _anchors(dest):
            broken.append(f"{target} (no such heading)")
    assert not broken, f"{_rel(path)}: broken relative links: {broken}"


@pytest.mark.skipif(sys.version_info < (3, 11), reason="tomllib needs Python 3.11+")
@pytest.mark.parametrize("path", _params("extras"))
def test_install_extras_exist(path: Path) -> None:
    import tomllib

    extras = set(
        tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "optional-dependencies"
        ]
    )
    named: set[str] = set()
    for group in re.findall(r"adapt-agent\[([^\]]+)\]", path.read_text(encoding="utf-8")):
        named |= {part.strip() for part in group.split(",")}
    unknown = named - extras - {"extra", "extras", "<extra>", "..."}
    assert not unknown, f"{_rel(path)} names extras pyproject.toml does not define: {unknown}"


#: Names and ids that are retired upstream or here, shown as if current. Kept
#: short and precise: each pattern matches only the retired *usage*, not a
#: sentence that explains the rename.
RETIRED: dict[str, str] = {
    r"\bChatAgent\(": "MAF's ChatAgent is agent_framework.Agent since 1.0",
    r"\b(?:chat_)?client\.create_agent\((?!\.\.\.\))": "MAF clients expose as_agent()",
    r"\bgemini-2\.0-flash\b|\bgemini-1\.5-": "retired Gemini model id",
    r"\bclaude-opus-4-8\b|\bclaude-3-[0-9a-z-]+": "not a current Claude model id",
    r"\bvalidation_tolerance=": "validation_tolerance is refused (FutureWarning)",
    r"\|\s*plan\s*\|\s*bypassPermissions|Candidates:[^\n]*bypassPermissions": (
        "permission_mode is read-only to the optimizer; bypassPermissions is not a candidate"
    ),
    r"pip install ['\"]?agent-framework(?![-\w])": "use agent-framework-core, not the meta-package",
}


@pytest.mark.parametrize("path", _params("retired"))
def test_no_retired_names(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    hits = []
    for pattern, why in RETIRED.items():
        for m in re.finditer(pattern, text):
            line = text[: m.start()].count("\n") + 1
            hits.append(f"line {line}: {m.group(0)!r} -- {why}")
    assert not hits, f"{_rel(path)}: {hits}"


def test_every_doc_page_is_in_the_mkdocs_nav_once() -> None:
    nav = re.findall(r":\s*([\w/.-]+\.md)\s*$", (ROOT / "mkdocs.yml").read_text(), re.M)
    pages = sorted(_rel(p).removeprefix("docs/") for p in (ROOT / "docs").rglob("*.md"))
    assert sorted(nav) == pages, "mkdocs.yml nav must list every docs/ page exactly once"


# -- the pages people copy from are executed, not just parsed ------------------
#
# Compiling a snippet proves it is Python. It does not prove the names resolve at
# run time, that the arguments are accepted, or that the output the prose
# promises is what comes out. For the three pages a new user copies from, the
# Python blocks are run in order as one script (later blocks build on earlier
# ones, as they do for a reader), and every `adapt ...` command line is parsed
# by the real CLI parser.

EXECUTED_PAGES = ("README.md", "docs/quickstart.md", "docs/production.md")
CLI_CHECKED_PAGES = (*EXECUTED_PAGES, "docs/index.md", "docs/cli.md")


# A block that cannot run offline (it needs a model key and the reader's own
# agent) is marked with this comment on the line before its fence.  It is not
# executed; its imports are, and it is counted, so the marker cannot spread.
_LIVE_MARKER = "<!-- docs-test: needs-live-model -->"
LIVE_ONLY_BLOCKS = {"README.md": 1, "docs/quickstart.md": 0, "docs/production.md": 0}


def _split_live_blocks(text: str) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    lines = text.splitlines()
    offline, live = [], []
    for line, body in _python_blocks(text):
        # `line` is the fence's own 1-based line; the marker sits directly above.
        before = lines[line - 2].strip() if line >= 2 else ""
        (live if before == _LIVE_MARKER else offline).append((line, body))
    return offline, live


def _imports_only(body: str) -> str:
    import ast

    tree = ast.parse(body)
    kept = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    return "\n".join(ast.unparse(node) for node in kept)


@pytest.mark.parametrize("page", EXECUTED_PAGES)
def test_the_python_on_this_page_runs(page: str, tmp_path: Path) -> None:
    import os
    import subprocess

    offline, live = _split_live_blocks((ROOT / page).read_text(encoding="utf-8"))
    assert offline, f"{page} has no Python to run"
    assert len(live) == LIVE_ONLY_BLOCKS[page], (
        f"{page} marks {len(live)} block(s) as needing a live model; "
        f"{LIVE_ONLY_BLOCKS[page]} are allowed. Make the new block run offline."
    )
    parts = [(line, body) for line, body in offline]
    parts += [(line, _imports_only(body)) for line, body in live]
    script = tmp_path / "page.py"
    script.write_text(
        "\n\n".join(f"# --- {page}, line {line}\n{body}" for line, body in sorted(parts)),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    done = subprocess.run(
        # A warning from documented usage is a defect in the docs or the library.
        [sys.executable, "-W", "error", str(script)],
        cwd=tmp_path,  # the pages write files such as tuned.yaml
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert done.returncode == 0, f"{page} does not run as written:\n{done.stderr[-3000:]}"


def test_the_readme_block_that_needs_a_model_matches_the_api() -> None:
    """Not executed, so the calls it makes are checked against the signatures."""
    import inspect

    from adapt_agent.optimization import (
        EvaluationHarness,
        LLMJudge,
        OptimizableAgent,
        make_default_optimizer,
    )

    _, live = _split_live_blocks((ROOT / "README.md").read_text(encoding="utf-8"))
    ((_, body),) = live
    for call in (
        "LLMJudge(",
        "judge.as_metric(",
        "OptimizableAgent.from_agent(",
        "target.describe()",
        "make_default_optimizer(",
        ".optimize(target, data)",
    ):
        assert call in body, f"the README block no longer contains {call!r}; update this test"
    assert {"judge", "max_evals"} <= set(inspect.signature(make_default_optimizer).parameters)
    assert "primary_metric" in inspect.signature(EvaluationHarness).parameters
    assert callable(OptimizableAgent.from_agent) and callable(OptimizableAgent.describe)
    assert callable(LLMJudge.as_metric)


def _shell_commands(text: str) -> list[tuple[int, list[str]]]:
    """Every `adapt` / `adapt-agent` invocation in the page's shell blocks."""
    import shlex

    commands = []
    for m in _FENCE.finditer(text):
        if m.group(3).lower() not in ("bash", "sh", "shell", "console"):
            continue
        start = text[: m.start()].count("\n") + 2
        joined = re.sub(r"\\\n\s*", " ", m.group(4))
        for index, line in enumerate(joined.splitlines()):
            line = line.strip().removeprefix("$ ")
            # `cd examples && adapt train ...`: the part after the last `&&`.
            line = line.split("&&")[-1].strip()
            if not line.startswith(("adapt ", "adapt-agent ")):
                continue
            try:
                words = shlex.split(line, comments=True)
            except ValueError:
                continue
            commands.append((start + index, words[1:]))
    return commands


@pytest.mark.parametrize("page", CLI_CHECKED_PAGES)
def test_every_documented_command_line_is_one_the_cli_accepts(page: str, capsys) -> None:
    """A flag that was renamed or never existed fails here, not in a reader's terminal."""
    from adapt_agent import cli

    commands = _shell_commands((ROOT / page).read_text(encoding="utf-8"))
    problems = []
    for line, words in commands:
        if any(w in ("|", ">", "<", ";") for w in words):
            words = words[: min(i for i, w in enumerate(words) if w in ("|", ">", "<", ";"))]
        parser = cli.build_parser()
        try:
            _, unknown = parser.parse_known_args(words)
        except SystemExit as exc:
            if exc.code not in (0, None):  # --version / --help exit 0
                problems.append(f"{page}:{line}: `adapt {' '.join(words)}` is rejected")
            continue
        if unknown:
            problems.append(f"{page}:{line}: unknown argument(s) {unknown}")
    capsys.readouterr()
    assert not problems, "\n".join(problems)


def test_the_command_line_check_is_not_vacuous() -> None:
    """The pages that teach the CLI must actually contain commands for it to check."""
    found = {
        page: len(_shell_commands((ROOT / page).read_text(encoding="utf-8")))
        for page in CLI_CHECKED_PAGES
    }
    assert found["docs/cli.md"] >= 20, found
    assert found["README.md"] >= 3 and found["docs/quickstart.md"] >= 3, found
