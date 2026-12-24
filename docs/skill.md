# The bundled agent skill

ADAPT-Agent ships an **agent skill** inside its wheel. Installing the library
therefore also delivers the instructions a coding agent needs to use it — you
just have to put them where the agent looks:

```bash
uv add adapt-agent          # or: pip install adapt-agent
uv run adapt install skill  # or: adapt install skill
```

That copies the skill into `./.claude/skills/adapt-agent/`. An agent working in
the project discovers it automatically and loads it when a task matches its
description — writing evals, adding guardrails, or optimizing an agent.

## What a skill is

A skill is a folder containing a `SKILL.md` (YAML frontmatter plus markdown
instructions) and optional supporting files. Agents read the frontmatter
`description` to decide *when* the skill is relevant, then load the body — and
only the referenced files they actually need — to learn *how* to do the work.
This is why a skill beats pasting documentation into a prompt: the detail stays
out of context until it is needed.

The bundled skill is laid out as:

```
adapt-agent/
├── SKILL.md                      # when to use it, which control to reach for, core recipes
└── references/
    ├── evals.md                  # evaluate_agent, metrics and their semantics, trajectory and
    │                             #   multi-turn evals, CI gating and exit codes, judges
    ├── guardrails.md             # tool-call governance (ToolPolicy, approvals), the native
    │                             #   binding per framework, adapters, firewall / policy /
    │                             #   detector / trust / taint, observer and OpenTelemetry
    ├── harness.md                # building an agent on the library's own harness, and
    │                             #   training a model on its runs
    └── optimization.md           # tunable knobs, optimizers, what "improved" means
                                  #   (significance, held-out gain), training config
```

The skill teaches the library as it is now, including the parts that are easy to
get wrong from memory: tool calls are governed at each framework's native seam
rather than by wrapping the agent, an optimizer's `improved` is a significance
verdict, `adapt evaluate` can fail a CI job with distinct exit codes, and
`adapt optimize` keeps its winner only when given `--save-config`. Because
it ships in the wheel, re-run `adapt install skill --force` after upgrading so the
copy an agent reads matches the library you run.

## Installing

```bash
adapt install skill                       # every bundled skill -> ./.claude/skills
adapt install skill adapt-agent           # one named skill
adapt install skill --target user         # -> ~/.claude/skills (all your projects)
adapt install skill --dir path/to/skills  # any other directory
adapt install skill --force               # replace an existing installation
adapt install skill --json                # machine-readable result
```

| Target | Destination | Scope |
| --- | --- | --- |
| `project` (default) | `./.claude/skills/` | the current project; commit it to share with the team |
| `user` | `~/.claude/skills/` | every project you work on |
| `--dir PATH` | that directory | anything else that reads `SKILL.md` folders |

Installing is a copy, not a link, so the skill keeps working offline and can be
committed to version control. It never overwrites an existing installation
unless you pass `--force` — local edits are safe by default. `--force` replaces
the directory outright rather than merging, so files removed in a newer release
do not linger.

Upgrading the library does not move the copy already on disk. Re-run
`adapt install skill --force` after `pip install -U adapt-agent` to pick up the
new version.

## Checking an installation is current

Forgetting that re-run is silent, and the cost is not cosmetic: an agent reads
whatever `SKILL.md` is on disk, so a copy left behind by an old release keeps
prescribing its behaviour — including anything since fixed — with nothing in
the directory to say so. That happened in a real deployment, and it took a
hand diff against the wheel to find.

```bash
adapt skills --check              # exit 0 if current, 1 if missing, stale, or unversioned
adapt skills --check --target user
adapt skills --check --dir path/to/skills
adapt skills --check --json
```

The exit code is the useful part: put it beside the lint step in CI and a
forgotten re-run fails the build instead of quietly shipping old guidance.

```
  adapt-agent: installed 0.10.0, running 0.11.0 -- stale

Install with: adapt install skill adapt-agent --force
```

Each install records what produced it in a `.adapt-skill.json` manifest beside
the skill files, which is what `--check` reads. Five states are reported and
they need different fixes:

| State | Meaning | Fix |
| --- | --- | --- |
| up to date | matches the running library, unedited | none |
| not installed | no copy in the directory checked | `adapt install skill` |
| stale | installed by an older release | `--force` reinstall |
| version unknown | no manifest — installed before manifests existed, or copied by hand | `--force` reinstall |
| locally modified | files differ from what was installed | your call; `--force` discards the edits |

A local edit is reported but does **not** fail the check. Editing your own copy
is a supported thing to do, and a check that broke the build over it would only
teach people to stop running the check.

## Listing what is bundled

```bash
adapt skills          # names, file counts, and the first sentence of each description
adapt skills --json
```

## From Python

The same registry is importable, which is useful in a postinstall hook, a
project bootstrap script, or a test:

```python
from adapt_agent.skills import available_skills, get_skill, install_skill, validate_skill

[s.name for s in available_skills()]        # -> ["adapt-agent"]

skill = get_skill("adapt-agent")
skill.description                            # what an agent matches on
skill.files                                  # ("SKILL.md", "references/evals.md", ...)
skill.read("references/evals.md")            # file contents, straight from the wheel

result = install_skill("adapt-agent", target="project", force=True)
result.path                                  # .../.claude/skills/adapt-agent
result.replaced                              # True when an install was overwritten

validate_skill(skill)                        # [] when the skill is well-formed
```

Files are read through `importlib.resources`, so this works from a wheel, an
editable checkout, or a zipped distribution.

Skills of your own load the same way from disk: `Skill.from_path(path)` reads
one skill's directory, and `find_skills(path)` reads every skill in a
directory such as `.claude/skills`, leaving out a skill folder that is a link
leading outside it (load that one with `from_path` if you mean to). A skill loaded from disk lists its files
once, leaving out hidden files and links that lead outside its directory, and
`read()` reads only those, checking again as it opens one. A `SKILL.md` that
is itself a link leading outside is refused. The [harness](harness.md#skills) gives skills like
these to an agent. Nothing in `adapt_agent.skills`
imports an agent framework or an LLM SDK.

## Both console scripts

The CLI is published as `adapt-agent` and the shorter `adapt`; they are the same
program, so use whichever reads better:

```bash
adapt install skill
adapt-agent evaluate myapp.agents:agent --data golden.jsonl --metric checks
```

Under uv, prefix with `uv run` (`uv run adapt install skill`) or call it
directly once the environment is activated.

## Writing your own skill

The registry discovers any directory under `adapt_agent/skills/` that contains a
`SKILL.md`, so a fork can bundle house-specific skills the same way. Two rules
keep a skill portable:

1. **Frontmatter stays within the portable set** — `name`, `description`,
   `license`, `compatibility`, `metadata`, `allowed-tools`. Claude Code accepts
   more, but only these survive a claude.ai upload or the Skills API.
2. **`name` matches the directory name**, in lowercase-with-hyphens form.

`validate_skill()` checks the second, plus description length, and the test suite
runs it over every bundled skill — along with a check of the first, a link check (every relative markdown
link resolves to a file that ships) and a packaging check (every skill file is
covered by a `package-data` glob, so it actually reaches the wheel).

A good `description` is the whole game for discovery: it must say what the skill
does *and* when to use it, in terms that match how someone would phrase the
request. Keep `SKILL.md` itself short and push depth into `references/` files
that the agent loads only when needed.
