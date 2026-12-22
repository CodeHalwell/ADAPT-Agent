# Releasing to PyPI

Releases are cut by **bumping `__version__` and merging to `main`**. A GitHub
Actions workflow
([`.github/workflows/release.yml`](https://github.com/CodeHalwell/ADAPT-Agent/blob/main/.github/workflows/release.yml))
notices the new version, runs the full test matrix, builds and validates the
distributions with [uv](https://docs.astral.sh/uv/), publishes them to PyPI with
`uv publish`, creates the `vX.Y.Z` tag, and opens a GitHub Release.

Pushing a tag by hand still works and does exactly the same thing:

```bash
git tag -a v0.3.0 -m "v0.3.0"
git push origin v0.3.0
```

**Automatic does not mean unattended.** The `pypi` environment's required
reviewer still has to approve before anything is uploaded — the bump removes
the tag ceremony, not the human. That approval is the backstop against a stray
version bump publishing itself, so keep the reviewer configured.

Authentication uses **PyPI Trusted Publishing** (OIDC): GitHub proves the
workflow's identity to PyPI directly, so there is no API token stored in this
repository and nothing to rotate. That does require a one-time setup on PyPI —
see below.

Every action in the workflows is pinned to a **full commit SHA**, with the
release it corresponds to in a trailing comment:

```yaml
- uses: astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951 # v10.4.2
```

A tag can be moved to different code after you reviewed it; a commit cannot,
and the publish job holds the OIDC permission that uploads to PyPI. The comment
is checked, not trusted: `scripts/check_action_refs.py` (run in CI's lint job,
and so on the release path) asks each action's repository what that tag points
at and fails if it is not the pinned commit. Dependabot updates the SHA and the
comment together. When bumping by hand, take the SHA from
`git ls-remote --tags https://github.com/<owner>/<repo> <tag>`.

For `setup-uv` the comment must be a full `vX.Y.Z`: it stopped publishing
floating major tags after v7, so there is no `v8`, `v9` or `v10` to point at.

The action installs the latest uv release by default. Uploading attestations
needs uv 0.9.12 or later, so do not pin an older one with its `version:` input.

**Provenance.** Each file is published with a
[PEP 740](https://peps.python.org/pep-0740/) attestation, signed with the
workflow's OIDC identity, so PyPI shows which repository, workflow and commit
built a release. `uv publish` uploads attestations but does not make them:
[`astral-sh/attest-action`](https://github.com/astral-sh/attest-action) signs
the files in the step before, and the job stops if it cannot. There is
deliberately no `actions/attest-build-provenance` step as well, which would
record the same fact in a second place.

Releases up to 0.10.0 were published without this and have no provenance; a
published file cannot be given it later. To check a release, ask PyPI for it.
This prints `200` when it is there and `404` when it is not:

```bash
curl -s -o /dev/null -w '%{http_code}\n' \
  https://pypi.org/integrity/adapt-agent/X.Y.Z/adapt_agent-X.Y.Z-py3-none-any.whl/provenance
```

**What gates a release.** The release reuses `ci.yml`, so everything that
guards `main` guards a release: lint and type checks, the test matrix on
Python 3.11–3.14, the suite against each real framework at its latest release
and at the minimum its extra declares, the provider contract tests against the
real model SDKs, the vulnerability audit of the runtime dependencies, the
mutation check, the docs build, the minimum-dependency run, a wheel
installed and exercised on Linux, macOS and Windows, and the suite run from the
unpacked sdist. Note that the framework jobs install *latest* releases: a
breaking release of a framework can therefore hold up a release of this library
until the binding is fixed or that framework's extra is capped. That is
intended -- shipping a binding known to be broken against the current framework
is worse -- but it is the first place to look when a release run fails on code
that has not changed.

## One-time setup

`adapt-agent` has been on PyPI since 0.3.0, so steps 1 and 2 are done for this
repository. They are kept here in case either has to be set up again.

### 1. Create the trusted publisher on PyPI

`adapt-agent` was not on PyPI before its first release, so that release used a **pending
publisher** (a trusted publisher for a project that does not exist on PyPI yet;
it becomes a normal one the moment the first upload lands).

Go to [PyPI → Your projects → Publishing](https://pypi.org/manage/account/publishing/)
and add a pending publisher with exactly these values:

| Field | Value |
| --- | --- |
| PyPI project name | `adapt-agent` |
| Owner | `CodeHalwell` |
| Repository name | `ADAPT-Agent` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

The environment name matters: the workflow's publish job runs in a GitHub
environment called `pypi`, and PyPI checks it. A mismatch here is the most
common cause of a first release failing with an authentication error.

### 2. Create the GitHub environment

In the repository, go to **Settings → Environments → New environment** and
create one named `pypi`. Nothing else is required, but this is a good place to
add a **required reviewer** so a human has to approve the publish step — a
release then waits for that approval before anything reaches PyPI.

### 3. (Optional) The same again for TestPyPI

To rehearse releases, repeat step 1 on
[test.pypi.org](https://test.pypi.org/manage/account/publishing/) with
environment name `testpypi`, and create a matching `testpypi` GitHub
environment. Then use **Actions → Release → Run workflow** and pick
`testpypi` to run the entire pipeline against the test index without touching
the real one.

The publish target itself is already configured — `pyproject.toml` declares
TestPyPI under `[[tool.uv.index]]`, which is what `uv publish --index testpypi`
resolves. It is marked `explicit = true`, so it never participates in
dependency resolution.

### 4. (Optional) Publish the documentation site

The manual under `docs/` can be published to GitHub Pages. It is off until you
turn it on, and a release does not depend on it:

1. **Settings → Pages → Build and deployment → Source**: choose
   **GitHub Actions**. No branch needs choosing; nothing is committed to the
   repository.
2. GitHub creates a `github-pages` environment the first time. Under
   **Settings → Environments → github-pages → Deployment branches and tags**,
   allow `main` (the default rule does). Add `v*` tags as well if you ever
   release by pushing a tag by hand, since that run deploys from the tag.

From then on the last job of the release workflow (`docs`) builds the site with
`mkdocs build --strict` and deploys it, after the package has reached PyPI, so
the published manual always describes a version that can be installed.
Pre-releases and TestPyPI rehearsals do not deploy. For a docs-only correction
between releases, use **Actions → Docs → Run workflow** on `main`.

Until step 1 is done the job builds the site, prints a notice saying that Pages
is not enabled, and finishes green. Once the site is live, point the
`Documentation` URL in `pyproject.toml` at it; that link is deliberately left on
the repository until there is a site to link to.

## Cutting a release

1. **Update the version.** Edit `__version__` in `adapt_agent/__init__.py`.
   That is the single source of truth — `pyproject.toml` reads it via
   `[tool.setuptools.dynamic]`, and the workflow refuses to publish if the tag
   disagrees with it.
2. **Update `CHANGELOG.md`.** Rename the `[Unreleased]` heading to the new
   version with today's date, and open a fresh `[Unreleased]` section above it.
   Update the compare links at the foot of the file to match. For a new minor
   version, also move the supported-versions table in `SECURITY.md` forward; a
   test fails until it is.
3. **Merge that to `main`** through the usual PR flow. Merging is what starts
   the release: the workflow asks PyPI whether the new version exists yet, and
   publishes it when it does not.
4. **Watch the run** under Actions → Release, and approve the publish step when
   it pauses on the `pypi` environment.

That is the whole flow — no tag to push. The workflow creates `vX.Y.Z` itself,
after the upload succeeds, so a tag always means "this is on PyPI".

Pushing a tag by hand is still supported and takes the same path, which is
useful when you want the tag to exist before the publish, or to re-run a
release whose upload failed.

### Why it asks PyPI rather than diffing the commit

"Has this version already been released?" is answered by querying the index the
upload would go to, not by comparing `__version__` against the previous commit.
That answer stays correct for a revert, a re-run, a merge commit, a hand-pushed
tag, and a branch that lands out of order. If PyPI cannot be reached the answer
is *no release* — a missed release is recoverable, and a PyPI filename can never
be reused.

An ordinary commit to `main` therefore costs one short job: the version check
runs, finds the version already published, and everything downstream is skipped.

Versions follow [Semantic Versioning](https://semver.org/). A PEP 440
pre-release suffix (`v0.3.0rc1`, `v0.3.0b1`, `v0.3.0.dev1`) is detected
automatically and marks the GitHub Release as a pre-release.

## What the workflow checks before publishing

Publishing is irreversible — a version number on PyPI can never be reused, even
after deletion — so the pipeline front-loads everything that could go wrong:

| Stage | Check |
| --- | --- |
| `version` | Whether the version is already on PyPI — a published version is never republished. |
| `version` | On a hand-pushed tag, that the tag matches `adapt_agent.__version__`, so `v0.3.0` cannot ship `0.2.0`. |
| `ci` | The same lint, type-check and 3.11–3.14 test matrix that guards `main`, re-run on the released commit. |
| `build` | Built with `uv build --no-sources`, then `twine check --strict` (via `uvx`) on both artifacts. |
| `build` | The built filenames carry the expected version. |
| `build` | The wheel really contains `SKILL.md` and its reference files, `py.typed`, and both console scripts; the sdist carries the skill too. |
| `build` | A clean `uv venv` installs the wheel, runs `adapt --version`, and runs `adapt install skill` end to end. |
| `publish-pypi` | Signs each file (PEP 740), then runs `uv publish --trusted-publishing always` in the `pypi` environment, which uploads the attestations too. `--check-url` makes a re-run skip files already on the index. |
| `github-release` | Creates the tag (when it does not already exist) and the GitHub Release, with generated notes and the exact artifacts that went to PyPI. |
| `docs` | After a real (non-pre-release) publish: builds the manual with `mkdocs build --strict` and deploys it to GitHub Pages if Pages is enabled; otherwise skips with a notice. A failure here cannot affect what was published. |

The skill and console-script assertions exist because those are *packaging
data*, not code: if a `package-data` glob stopped matching, the tests would
still pass while the published wheel silently lost `adapt install skill`. The
release refuses to publish such a wheel.

## Troubleshooting

**`Trusted publishing exchange failure` / 403 on upload.** The publisher on
PyPI does not match the run. Re-check owner, repository, workflow filename
(`release.yml`) and environment (`pypi`) — all four must agree exactly.

**`Tag vX.Y.Z does not match adapt_agent.__version__`.** Bump `__version__`
and re-tag, or delete the tag and push the right one:

```bash
git tag -d v0.3.0 && git push origin :refs/tags/v0.3.0
```

**`File already exists` on upload.** That version was already published; PyPI
never allows reuse. Bump to the next patch version and tag again.

**The run published nothing.** After a merge to `main`, check that
`__version__` was bumped: a version already on PyPI is skipped by design. For a
hand-pushed tag, check that it matched `v*` — the workflow only triggers on tags
with a leading `v`.

## Publishing manually

Should the workflow ever be unavailable, the same artifacts can be produced and
uploaded by hand — though this bypasses every check above, so prefer the tag:

```bash
uv build --no-sources
uvx twine check --strict dist/*
uv publish --dry-run               # verify the upload without sending anything
uv publish --token "$PYPI_TOKEN"   # needs a PyPI API token
```

`uv publish --dry-run` is also the quickest way to sanity-check a build locally
before tagging: it validates the files against the index without uploading and
needs no credentials. It needs a recent uv — the flag is absent from older
releases (0.7.x), where `uvx twine check --strict dist/*` alone is the
equivalent local check.
