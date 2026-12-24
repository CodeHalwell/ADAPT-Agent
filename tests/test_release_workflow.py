"""A release is built and published from the commit, not from what an earlier run left behind.

Any job of a run on ``main`` can write to its cache, the test jobs too, where
every development dependency runs. A job that builds or publishes a release must
not take code from there: it makes the files that users install, or can upload in
the project's name.
"""

from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release.yml"
JOBS = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


@pytest.mark.parametrize("job", [name for name, job in JOBS.items() if "steps" in job])
def test_no_job_of_a_release_restores_a_cache(job):
    for step in JOBS[job]["steps"]:
        action, options = step.get("uses", ""), step.get("with", {})
        assert not action.startswith("actions/cache"), step
        if "/setup-uv@" in action:  # which has a cache unless told otherwise
            assert options.get("enable-cache") is False, step
        assert not options.get("cache"), step


def test_the_jobs_that_build_and_publish_are_among_them():
    assert {"build", "publish-pypi", "publish-testpypi"} <= set(JOBS)
