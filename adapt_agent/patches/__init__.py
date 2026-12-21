"""Patches and fixes for LLM agent frameworks."""

from __future__ import annotations

import logging
import operator
import re
import threading
import weakref
from importlib import metadata
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

_CLAUSE_RE = re.compile(r"^(~=|==|!=|>=|<=|>|<)?\s*(\d+(?:\.\d+)*)(\.\*)?$")
#: A PEP 440 version as packaging tools write it; the local label never affects ordering.
_VERSION_RE = re.compile(
    r"""^[vV]?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>\d*))?
    (?:-(?P<post_bare>\d+)|[-_.]?(?P<post>post|rev|r)[-_.]?(?P<post_n>\d*))?
    (?:[-_.]?(?P<dev>dev)[-_.]?(?P<dev_n>\d*))?
    (?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?$""",
    re.VERBOSE | re.IGNORECASE,
)
_PRE_LETTERS = {"alpha": "a", "beta": "b", "preview": "rc", "pre": "rc", "c": "rc"}


class _Version(NamedTuple):
    """A version as PEP 440 orders it. Compare :attr:`key`, not the tuple."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None
    post: int | None
    dev: int | None

    def key(self, width: int) -> tuple[Any, ...]:
        """Sort key, with the release padded to ``width`` segments.

        A dev release sorts before every pre-release of the same release, a
        pre-release before the release, a post-release after it.
        """
        release = self.release + (0,) * (width - len(self.release))
        if self.pre is not None:
            pre: tuple[int, str, int] = (1, *self.pre)
        elif self.post is None and self.dev is not None:
            pre = (0, "", 0)
        else:
            pre = (2, "", 0)
        post = (0, 0) if self.post is None else (1, self.post)
        dev = (1, 0) if self.dev is None else (0, self.dev)
        return self.epoch, release, pre, post, dev


_Clause = tuple[str, tuple[int, ...], bool]


def parse_requirement(requirement: str) -> list[_Clause]:
    """Parse ``">=1.2,<2"`` into clauses, or raise ``ValueError``.

    The supported subset of PEP 440: comma-separated clauses, each an optional
    operator (``==`` when omitted; ``== != >= <= > < ~=``) and a dotted numeric
    release, with a trailing ``.*`` allowed on ``==`` and ``!=``. The
    requirement names plain releases only -- no epoch, pre-release, local
    label or environment marker -- but the *version* it is checked against may
    be any PEP 440 version and is ordered as PEP 440 orders it (see
    :func:`satisfies`).
    """
    clauses: list[_Clause] = []
    for raw in requirement.split(","):
        match = _CLAUSE_RE.match(raw.strip())
        if match is None:
            raise ValueError(
                f"Unsupported version requirement clause {raw.strip()!r} in {requirement!r}; "
                "expected e.g. '>=1.2,<2', '==0.4.*' or '~=1.4'"
            )
        op = match.group(1) or "=="
        release = tuple(int(part) for part in match.group(2).split("."))
        wildcard = match.group(3) is not None
        if wildcard and op not in ("==", "!="):
            raise ValueError(f"'.*' is only supported with == and != (got {raw.strip()!r})")
        if op == "~=" and len(release) < 2:
            raise ValueError(f"'~=' needs at least two release segments (got {raw.strip()!r})")
        clauses.append((op, release, wildcard))
    return clauses


def parse_release(version: str) -> _Version | None:
    """``version`` parsed as PEP 440, or ``None`` if it is not one."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        return None
    pre = None
    if match["pre"] is not None:
        letter = match["pre"].lower()
        pre = (_PRE_LETTERS.get(letter, letter), int(match["pre_n"] or 0))
    post = None
    if match["post_bare"] is not None:
        post = int(match["post_bare"])
    elif match["post"] is not None:
        post = int(match["post_n"] or 0)
    return _Version(
        int(match["epoch"] or 0),
        tuple(int(part) for part in match["release"].split(".")),
        pre,
        post,
        None if match["dev"] is None else int(match["dev_n"] or 0),
    )


def satisfies(version: _Version, clauses: list[_Clause]) -> bool:
    """Whether ``version`` meets every clause, ordered as PEP 440 orders versions.

    ``2.0rc1`` is before ``2.0`` (so it does not meet ``>=2.0``), ``1.4.post1``
    is after ``1.4`` (so it is not ``==1.4`` or ``<=1.4``), and a version with
    an epoch is after every version without one. As in PEP 440, ``>1.4`` does
    not admit ``1.4.post1`` and ``<2`` does not admit ``2.0rc1``.
    """
    return all(meets(version, op, wanted, wildcard) for op, wanted, wildcard in clauses)


#: The clause operators that are a plain comparison of sort keys.
_PLAIN_COMPARISONS = {
    "==": operator.eq,
    "!=": operator.ne,
    ">=": operator.ge,
    "<=": operator.le,
}


def meets(version: _Version, op: str, wanted: tuple[int, ...], wildcard: bool) -> bool:
    """Whether ``version`` meets the one clause ``op wanted`` (``.*`` if ``wildcard``)."""
    width = max(len(version.release), len(wanted))
    have = version.key(width)
    want = _Version(0, wanted, None, None, None).key(width)
    same_release = version.epoch == 0 and have[1] == want[1]
    if wildcard:
        prefix = version.epoch == 0 and have[1][: len(wanted)] == wanted
        return prefix if op == "==" else not prefix
    if op in _PLAIN_COMPARISONS:
        return bool(_PLAIN_COMPARISONS[op](have, want))
    if op == ">":
        return have > want and not (same_release and version.post is not None)
    if op == "<":
        return have < want and not same_release
    # "~=": at least this release, within the same series
    return have >= want and version.epoch == 0 and have[1][: len(wanted) - 1] == wanted[:-1]


class PatchManager:
    """Manages patches and fixes for LLM agent frameworks.

    Provides a system for applying framework-specific patches
    to address bugs, security issues, or add enhancements.

    A patch is applied **per target**: applying ``p`` to client ``a`` says
    nothing about client ``b``, and ``apply_patch("p", b)`` patches ``b``.
    Applying the same patch to the same target again is a no-op.

    Each applied target is remembered by ``id(target)`` together with something
    that keeps that id meaningful: a weak reference where the target allows one
    (the entry dies with the target, so a recycled id is never mistaken for it),
    otherwise the target itself, which pins it -- and its id -- for the
    manager's life.
    """

    def __init__(self) -> None:
        """Initialize the PatchManager."""
        self._patches: dict[str, dict[str, Any]] = {}
        # patch id -> {id(target): a reference keeping that id meaningful}
        self._applied: dict[str, dict[int, Any]] = {}
        self._lock = threading.RLock()

    def register_patch(
        self,
        patch_id: str,
        framework: str,
        description: str,
        patch_func: Any,
        version_requirement: str | None = None,
    ) -> None:
        """Register a patch.

        Args:
            patch_id: Unique identifier for the patch
            framework: Target framework name. When ``version_requirement`` is
                set this is also the *distribution* name the installed version
                is looked up under (unless :meth:`apply_patch` is told the
                version).
            description: Patch description
            patch_func: Function that applies the patch
            version_requirement: Versions of ``framework`` the patch is for,
                e.g. ``">=1.2,<2"``, ``"==0.4.*"`` or ``"~=1.4"`` (see
                :func:`parse_requirement` for the supported subset). Enforced
                by :meth:`apply_patch`: outside the range, or when the version
                cannot be determined, the patch is **not** applied.

        Raises:
            ValueError: if ``version_requirement`` cannot be parsed.
        """
        clauses = parse_requirement(version_requirement) if version_requirement else None
        with self._lock:
            self._patches[patch_id] = {
                "framework": framework,
                "description": description,
                "patch_func": patch_func,
                "version_requirement": version_requirement,
                "_clauses": clauses,
            }
            # A re-registered id is a new patch, which must not be reported as applied.
            self._applied.pop(patch_id, None)

    def _version_allows(self, patch_id: str, patch: dict[str, Any], version: str | None) -> bool:
        clauses = patch["_clauses"]
        if clauses is None:
            return True
        framework = patch["framework"]
        if version is None:
            try:
                version = metadata.version(framework)
            except (metadata.PackageNotFoundError, ValueError):  # ValueError: an empty name
                logger.error(
                    "Not applying patch %s: it requires %s %s but no distribution of that "
                    "name is installed; pass version= to apply_patch",
                    patch_id,
                    framework,
                    patch["version_requirement"],
                )
                return False
        release = parse_release(str(version))
        if release is None:
            logger.error(
                "Not applying patch %s: %r is not a PEP 440 version",
                patch_id,
                version,
            )
            return False
        if not satisfies(release, clauses):
            logger.warning(
                "Not applying patch %s: %s %s is outside its requirement %s",
                patch_id,
                framework,
                version,
                patch["version_requirement"],
            )
            return False
        return True

    def _is_applied_to(self, patch_id: str, target: Any) -> bool:
        held = self._applied.get(patch_id, {}).get(id(target))
        if held is None:
            return False
        if isinstance(held, weakref.ref):
            return held() is target
        return held is target

    def _mark_applied(self, patch_id: str, target: Any) -> None:
        targets = self._applied.setdefault(patch_id, {})
        key = id(target)

        def forget(ref: Any, targets: dict[int, Any] = targets, key: int = key) -> None:
            with self._lock:
                if targets.get(key) is ref:
                    del targets[key]

        try:
            targets[key] = weakref.ref(target, forget)
        except TypeError:
            targets[key] = target

    def apply_patch(self, patch_id: str, target: Any, version: str | None = None) -> bool:
        """Apply a patch to a target.

        Args:
            patch_id: Patch identifier
            target: Target object to patch
            version: The framework version ``target`` belongs to, for a patch
                registered with a ``version_requirement``. Defaults to the
                installed version of the distribution named by the patch's
                ``framework``.

        Returns:
            True if the patch is applied to ``target`` (now, or already);
            False if it is unknown, its version requirement is not met or
            cannot be checked, or the patch function raised.
        """
        # Held across the call so two threads cannot both apply the same patch.
        with self._lock:
            patch = self._patches.get(patch_id)
            if patch is None:
                return False

            if self._is_applied_to(patch_id, target):
                return True

            if not self._version_allows(patch_id, patch, version):
                return False

            try:
                patch["patch_func"](target)
            except Exception as e:
                logger.error("Error applying patch %s: %s", patch_id, type(e).__name__)
                logger.debug("Patch %s failure detail", patch_id, exc_info=True)
                return False
            self._mark_applied(patch_id, target)
            return True

    def list_patches(
        self,
        framework: str | None = None,
    ) -> list[dict[str, Any]]:
        """List available patches.

        Args:
            framework: Filter by framework name

        Returns:
            List of patch metadata. ``applied`` is whether the patch has been
            applied to at least one (still living) target; ``applied_count``
            is to how many.
        """
        patches = []

        with self._lock:
            snapshot = list(self._patches.items())
            counts = {patch_id: len(targets) for patch_id, targets in self._applied.items()}

        for patch_id, patch_data in snapshot:
            if framework and patch_data["framework"] != framework:
                continue

            patches.append(
                {
                    "patch_id": patch_id,
                    "framework": patch_data["framework"],
                    "description": patch_data["description"],
                    "version_requirement": patch_data["version_requirement"],
                    "applied": counts.get(patch_id, 0) > 0,
                    "applied_count": counts.get(patch_id, 0),
                }
            )

        return patches

    def is_applied(self, patch_id: str, target: Any = None) -> bool:
        """Check if a patch has been applied.

        Args:
            patch_id: Patch identifier
            target: The object to ask about. Omitted, the answer is whether
                the patch has been applied to *any* target.

        Returns:
            True if applied, False otherwise
        """
        with self._lock:
            if target is None:
                return bool(self._applied.get(patch_id))
            return self._is_applied_to(patch_id, target)


__all__ = ["PatchManager"]
