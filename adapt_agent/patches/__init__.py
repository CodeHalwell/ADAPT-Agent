"""Patches and fixes for LLM agent frameworks."""

from __future__ import annotations

import logging
import re
import threading
import weakref
from importlib import metadata
from typing import Any

logger = logging.getLogger(__name__)

_CLAUSE_RE = re.compile(r"^(~=|==|!=|>=|<=|>|<)?\s*(\d+(?:\.\d+)*)(\.\*)?$")
_RELEASE_RE = re.compile(r"^[vV]?(\d+(?:\.\d+)*)")

_Clause = tuple[str, tuple[int, ...], bool]


def _parse_requirement(requirement: str) -> list[_Clause]:
    """Parse ``">=1.2,<2"`` into clauses, or raise ``ValueError``.

    The supported subset of PEP 440: comma-separated clauses, each an optional
    operator (``==`` when omitted; ``== != >= <= > < ~=``) and a dotted numeric
    release, with a trailing ``.*`` allowed on ``==`` and ``!=``. Markers,
    epochs and pre/post-release ordering are not supported.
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


def _release(version: str) -> tuple[int, ...] | None:
    """The numeric release of a version string (``"1.4.2rc1"`` -> ``(1, 4, 2)``)."""
    match = _RELEASE_RE.match(version.strip())
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _satisfies(version: tuple[int, ...], clauses: list[_Clause]) -> bool:
    for op, wanted, wildcard in clauses:
        width = max(len(version), len(wanted))
        have = version + (0,) * (width - len(version))
        want = wanted + (0,) * (width - len(wanted))
        if wildcard:
            prefix = have[: len(wanted)] == wanted
            ok = prefix if op == "==" else not prefix
        elif op == "==":
            ok = have == want
        elif op == "!=":
            ok = have != want
        elif op == ">=":
            ok = have >= want
        elif op == "<=":
            ok = have <= want
        elif op == ">":
            ok = have > want
        elif op == "<":
            ok = have < want
        else:  # "~=": at least this release, within the same series
            ok = have >= want and have[: len(wanted) - 1] == wanted[:-1]
        if not ok:
            return False
    return True


class PatchManager:
    """Manages patches and fixes for LLM agent frameworks.

    Provides a system for applying framework-specific patches
    to address bugs, security issues, or add enhancements.

    A patch is applied **per target**: applying ``p`` to client ``a`` says
    nothing about client ``b``, and ``apply_patch("p", b)`` patches ``b``.
    Applying the same patch to the same target again is a no-op.
    """

    def __init__(self) -> None:
        """Initialize the PatchManager."""
        self._patches: dict[str, dict[str, Any]] = {}
        # patch id -> {id(target): a reference that keeps that id meaningful}.
        # A weak reference where the target allows one (the entry dies with the
        # target, so a recycled id is never mistaken for it); otherwise the
        # target itself, which pins it -- and its id -- for the manager's life.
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
                :func:`_parse_requirement` for the supported subset). Enforced
                by :meth:`apply_patch`: outside the range, or when the version
                cannot be determined, the patch is **not** applied.

        Raises:
            ValueError: if ``version_requirement`` cannot be parsed.
        """
        clauses = _parse_requirement(version_requirement) if version_requirement else None
        with self._lock:
            self._patches[patch_id] = {
                "framework": framework,
                "description": description,
                "patch_func": patch_func,
                "version_requirement": version_requirement,
                "_clauses": clauses,
            }
            # A re-registered id is a different patch: reporting it as already
            # applied would mean the new function never runs.
            self._applied.pop(patch_id, None)

    def _version_allows(self, patch_id: str, patch: dict[str, Any], version: str | None) -> bool:
        clauses = patch["_clauses"]
        if clauses is None:
            return True
        framework = patch["framework"]
        if version is None:
            try:
                version = metadata.version(framework)
            except metadata.PackageNotFoundError:
                logger.error(
                    "Not applying patch %s: it requires %s %s but no distribution of that "
                    "name is installed; pass version= to apply_patch",
                    patch_id,
                    framework,
                    patch["version_requirement"],
                )
                return False
        release = _release(str(version))
        if release is None:
            logger.error(
                "Not applying patch %s: cannot read a release number from version %r",
                patch_id,
                version,
            )
            return False
        if not _satisfies(release, clauses):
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

        def _forget(ref: Any, targets: dict[int, Any] = targets, key: int = key) -> None:
            with self._lock:
                if targets.get(key) is ref:
                    del targets[key]

        try:
            targets[key] = weakref.ref(target, _forget)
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
