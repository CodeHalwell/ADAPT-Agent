#!/usr/bin/env python3
"""Verify every ``uses:`` ref in .github/workflows/ actually resolves.

GitHub resolves action refs while *preparing* a workflow run, before any step
executes, so a typo'd or retired ref fails the whole run with

    Unable to resolve action `owner/repo@ref`, unable to find version `ref`

For release.yml that only happens once a tag is pushed -- the most expensive
place to discover it. This check moves that failure into ordinary CI.

The trap this was written for: ``astral-sh/setup-uv`` published floating major
tags (``v1``..``v7``) and then stopped, so ``@v8``/``@v9``/``@v10`` look
perfectly reasonable but do not exist. Only full ``vX.Y.Z`` tags do.

Commit pins
-----------
The workflows pin every action to a full commit SHA with the release it
corresponds to in a trailing comment::

    - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1

A tag can be moved to different code after review; a SHA cannot. But a SHA is
opaque, so the comment is what a human (and Dependabot) reads -- and a comment
can be wrong. For a labelled pin this check therefore asks the action's
repository what that tag points at and fails if it is not the pinned commit:
the label is verified, not trusted. A pin with no label cannot be checked and
is accepted as it stands.

Run locally with::

    python3 scripts/check_action_refs.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"

# `uses: owner/repo@ref`, optionally with a leading list dash. Local (`./...`)
# and docker (`docker://...`) uses have no remote to check and are skipped by
# the owner/repo shape itself.
USES = re.compile(
    r"^\s*(?:-\s*)?uses:\s*([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)(?:/[A-Za-z0-9._/-]+)?"
    r"@([A-Za-z0-9._/-]+)",
    re.MULTILINE,
)
#: The same, also capturing a trailing ``# vX.Y.Z`` label (empty when absent).
USES_LABELLED = re.compile(USES.pattern + r"[ \t]*(?:#[ \t]*(\S+))?", re.MULTILINE)
SHA = re.compile(r"^[0-9a-f]{40}$")


def remote_refs(repo: str) -> dict[str, set[str]] | None:
    """``{short ref name: commit SHAs}`` published by ``repo``; None if unreachable.

    An annotated tag has two SHAs -- the tag object and the commit it peels to
    -- and either may be what a pin names, so both are kept.

    Unreachable is deliberately not a failure: a network blip must not turn this
    into a flaky gate. A *reachable* remote missing the ref is the real bug.
    """
    try:
        proc = subprocess.run(
            ["git", "ls-remote", "--tags", "--heads", f"https://github.com/{repo}"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    refs: dict[str, set[str]] = {}
    for line in proc.stdout.splitlines():
        sha, _, ref = line.partition("\t")
        _, _, ref = ref.partition("refs/")
        if not ref:
            continue
        ref = ref.removesuffix("^{}")
        name = ref.split("/", 1)[-1] if "/" in ref else ref
        refs.setdefault(name, set()).add(sha.strip())
    return refs or None


def main() -> int:
    pinned: dict[str, set[Path]] = {}
    labels: dict[str, set[str]] = {}
    for workflow in sorted(WORKFLOWS.glob("*.y*ml")):
        for repo, ref, label in USES_LABELLED.findall(workflow.read_text(encoding="utf-8")):
            use = f"{repo}@{ref}"
            pinned.setdefault(use, set()).add(workflow)
            if label:
                labels.setdefault(use, set()).add(label)

    if not pinned:
        print("No external action refs found -- nothing to check.")
        return 0

    broken, skipped = [], []
    mismatched: dict[str, list[str]] = {}
    cache: dict[str, set[str] | None] = {}

    for use in sorted(pinned):
        repo, _, ref = use.partition("@")
        if SHA.match(ref) and not labels.get(use):
            print(f"  ok       {use}  (commit pin)")
            continue
        if repo not in cache:
            cache[repo] = remote_refs(repo)
        refs = cache[repo]
        if refs is None:
            skipped.append(use)
            print(f"  skipped  {use}  (remote unreachable)")
        elif SHA.match(ref):
            # A labelled commit pin: the label must be a real tag, and that tag
            # must point at exactly this commit.
            wrong = sorted(label for label in labels[use] if ref not in refs.get(label, ()))
            if wrong:
                broken.append(use)
                mismatched[use] = wrong
                print(f"  MISSING  {use}  (is not what {', '.join(wrong)} points at)")
            else:
                print(f"  ok       {use}  (commit pin, = {', '.join(sorted(labels[use]))})")
        elif ref in refs:
            print(f"  ok       {use}")
        else:
            broken.append(use)
            print(f"  MISSING  {use}")

    if broken:
        print()
        for use in broken:
            where = ", ".join(sorted(p.name for p in pinned[use]))
            repo = use.partition("@")[0]
            if use in mismatched:
                label = mismatched[use][0]
                actual = sorted((cache[repo] or {}).get(label, ()))
                print(
                    f"::error::{use} is labelled {label} but that tag "
                    + (f"points at {', '.join(actual)}" if actual else "does not exist")
                    + f" (used in {where})"
                )
            else:
                print(f"::error::{use} does not resolve (used in {where})")
            newest = sorted(
                (r for r in (cache[repo] or ()) if re.fullmatch(r"v\d+\.\d+\.\d+", r)),
                key=lambda r: [int(n) for n in r.lstrip("v").split(".")],
            )
            if newest:
                print(f"::error::  newest full version published by {repo}: {newest[-1]}")
        print(
            f"\n{len(broken)} action ref(s) do not resolve, or are not the release their "
            "comment says they are."
        )
        return 1

    print(f"\nAll {len(pinned) - len(skipped)} checked action ref(s) resolve.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
