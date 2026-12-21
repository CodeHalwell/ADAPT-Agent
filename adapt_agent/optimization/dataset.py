"""Golden datasets for agent evaluation and optimization.

A :class:`GoldenDataset` is an ordered collection of :class:`Example` records,
each pairing an agent input with an (optional) expected output and arbitrary
metadata. Optimizers evaluate candidate configurations against the dataset and
keep the configuration that scores best.

Loading is dependency-free: lists of dicts, JSON, JSON Lines, and CSV are all
supported using only the standard library. Splitting and sampling are
deterministic when a seed is supplied so optimization runs are reproducible.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Keys recognised as the *input* field when loading from records/files.
_INPUT_KEYS = ("inputs", "input", "question", "prompt", "query", "request")
#: Keys recognised as the *expected output* field; never ``"output"`` (see Example.from_record).
_EXPECTED_KEYS = ("expected", "expected_output", "answer", "label", "target", "gold")


def stable(value: Any) -> str:
    """A deterministic text rendering of a row field, for hashing and grouping."""
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=repr)
    except (TypeError, ValueError):
        return repr(value)


def metadata_key(name: str) -> Any:
    def key(example: Example) -> Any:
        return example.metadata.get(name)

    return key


def group_rows(examples: Any, group_by: str | Any) -> list[list[Example]]:
    """Rows sharing a ``group_by`` key, in order of each group's first row."""
    key = group_by if callable(group_by) else metadata_key(group_by)
    groups: dict[str, list[Example]] = {}
    for example in examples:
        groups.setdefault(stable(key(example)), []).append(example)
    return list(groups.values())


def group_indices(
    examples: list[Example], order: list[int], group_by: str | Any
) -> list[list[int]]:
    """The indices in ``order`` grouped by their rows' ``group_by`` key, first-met group first."""
    key = group_by if callable(group_by) else metadata_key(group_by)
    groups: dict[str, list[int]] = {}
    for index in order:
        groups.setdefault(stable(key(examples[index])), []).append(index)
    return list(groups.values())


@dataclass
class Example:
    """A single golden record: an input, its expected output, and metadata.

    Args:
        inputs: The input handed to the agent. May be a string, a messages list,
            or any payload the wrapped agent accepts.
        expected: The reference / gold output, if known. ``None`` for unlabeled
            examples (still usable with reference-free metrics such as an
            LLM-as-judge rubric).
        metadata: Free-form annotations (difficulty, tags, ids, judge criteria).
    """

    inputs: Any
    expected: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_record(
        cls,
        record: dict[str, Any],
        *,
        input_key: str | None = None,
        expected_key: str | None = None,
    ) -> Example:
        """Build an :class:`Example` from a loosely-structured dict.

        The input and expected fields are located by trying the well-known key
        names in :data:`_INPUT_KEYS` / :data:`_EXPECTED_KEYS`. Any remaining keys
        become metadata, so extra columns survive the round-trip.

        ``"output"`` is deliberately not an expected key: it is the usual name
        for an agent's *produced* output, so auto-mapping it to ``expected``
        would silently treat a model's own answer as ground truth. Pass
        ``expected_key="output"`` if a file really stores the gold answer
        under that name.

        Args:
            record: The source mapping.
            input_key: Explicit column name for the input field. When given it
                takes priority over auto-detection (and the named column is
                always consumed, even if its value is ``None``/absent).
            expected_key: Explicit column name for the expected/gold field.
                Takes priority over auto-detection.
        """
        record = dict(record)
        if input_key is not None:
            inputs = record.pop(input_key, None)
        else:
            inputs = pop_first(record, _INPUT_KEYS)
        if expected_key is not None:
            expected = record.pop(expected_key, None)
        else:
            expected = pop_first(record, _EXPECTED_KEYS)
        # An explicit metadata mapping is merged with leftover columns.
        meta = record.pop("metadata", None)
        metadata: dict[str, Any] = dict(meta) if isinstance(meta, dict) else {}
        metadata.update(record)
        if "turns" in metadata:
            # Validated at load, so a malformed conversation fails before any agent call is paid for.
            metadata["turns"] = normalise_turns(metadata["turns"])
        return cls(inputs=inputs, expected=expected, metadata=metadata)

    @property
    def turns(self) -> list[dict[str, Any]] | None:
        """The scripted user turns of a multi-turn row, or ``None`` for a single turn.

        Each turn is a mapping with ``input`` and, optionally, ``expected``,
        ``score`` (``False`` for a setup turn that is run but not scored) and any
        per-turn metadata (``check``, ``criteria``, ``expected_tools``, ...).
        """
        turns = self.metadata.get("turns") if isinstance(self.metadata, dict) else None
        return turns if isinstance(turns, list) else None

    @property
    def is_conversation(self) -> bool:
        """Whether this row is a multi-turn conversation (see :attr:`turns`)."""
        return self.turns is not None


def normalise_turns(raw: Any) -> list[dict[str, Any]]:
    """Validate a ``turns`` list and give every turn ``input`` / ``expected`` keys."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("'turns' must be a non-empty list of turn mappings")
    turns: list[dict[str, Any]] = []
    for position, turn in enumerate(raw):
        if isinstance(turn, str):
            turns.append({"input": turn, "expected": None})
            continue
        if not isinstance(turn, dict):
            raise ValueError(f"turns[{position}] must be a mapping or a string, got {turn!r}")
        turn = dict(turn)
        if not any(key in turn for key in _INPUT_KEYS):
            raise ValueError(f"turns[{position}] has no input (one of {list(_INPUT_KEYS)})")
        normalised = {"input": pop_first(turn, _INPUT_KEYS)}
        normalised["expected"] = pop_first(turn, _EXPECTED_KEYS)
        normalised.update(turn)
        turns.append(normalised)
    return turns


def pop_first(record: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in record:
            return record.pop(key)
    return None


class GoldenDataset:
    """An ordered collection of :class:`Example` records.

    Supports iteration, indexing, slicing, deterministic shuffling/splitting,
    and sampling. Construct directly from examples or via the ``from_*`` loaders.
    """

    def __init__(self, examples: Iterable[Example] = ()):
        self._examples: list[Example] = list(examples)
        for i, ex in enumerate(self._examples):
            if not isinstance(ex, Example):
                raise TypeError(f"GoldenDataset item {i} is not an Example: {type(ex)!r}")

    # -- construction ----------------------------------------------------------

    @classmethod
    def from_list(
        cls,
        records: Iterable[Example | dict[str, Any]],
        *,
        input_key: str | None = None,
        expected_key: str | None = None,
    ) -> GoldenDataset:
        """Build a dataset from a list of :class:`Example` or plain dicts.

        ``input_key``/``expected_key`` override the auto-detected column names
        for dict records (see :meth:`Example.from_record`). They are ignored for
        records that are already :class:`Example` instances.
        """
        examples: list[Example] = []
        for record in records:
            if isinstance(record, Example):
                examples.append(record)
            elif isinstance(record, dict):
                examples.append(
                    Example.from_record(record, input_key=input_key, expected_key=expected_key)
                )
            else:
                raise TypeError(f"Cannot build Example from {type(record)!r}")
        return cls(examples)

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        input_key: str | None = None,
        expected_key: str | None = None,
    ) -> GoldenDataset:
        """Load from a JSON file containing a list of records (or ``{"examples": [...]}``).

        ``input_key``/``expected_key`` override auto-detected column names.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "examples" in data:
            data = data["examples"]
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list or an object with an 'examples' list")
        return cls.from_list(data, input_key=input_key, expected_key=expected_key)

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        *,
        input_key: str | None = None,
        expected_key: str | None = None,
    ) -> GoldenDataset:
        """Load from a JSON Lines file (one JSON object per line).

        ``input_key``/``expected_key`` override auto-detected column names.
        """
        examples: list[Example] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            examples.append(
                Example.from_record(
                    json.loads(line), input_key=input_key, expected_key=expected_key
                )
            )
        return cls(examples)

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        input_key: str | None = None,
        expected_key: str | None = None,
    ) -> GoldenDataset:
        """Load from a CSV file with a header row.

        Empty cells are mapped to ``None`` so an unfilled expected column yields
        an unlabeled example (rather than a stray empty string read as the gold
        answer). ``input_key``/``expected_key`` override auto-detected columns.
        """
        with Path(path).open(newline="", encoding="utf-8") as fh:
            rows = [
                {k: (None if v == "" else v) for k, v in row.items()} for row in csv.DictReader(fh)
            ]
        return cls.from_list(rows, input_key=input_key, expected_key=expected_key)

    # -- sequence protocol -----------------------------------------------------

    def __iter__(self) -> Iterator[Example]:
        return iter(self._examples)

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int | slice) -> Example | GoldenDataset:
        if isinstance(index, slice):
            return GoldenDataset(self._examples[index])
        return self._examples[index]

    def __bool__(self) -> bool:
        return bool(self._examples)

    @property
    def examples(self) -> list[Example]:
        """A shallow copy of the underlying example list."""
        return list(self._examples)

    # -- transforms ------------------------------------------------------------

    def shuffled(self, seed: int | None = None) -> GoldenDataset:
        """Return a new, deterministically shuffled dataset."""
        items = list(self._examples)
        random.Random(seed).shuffle(items)
        return GoldenDataset(items)

    def split(
        self,
        train: float = 0.8,
        *,
        seed: int | None = None,
        shuffle: bool = True,
        stratify_by: str | Any = None,
        group_by: str | Any = None,
    ) -> tuple[GoldenDataset, GoldenDataset]:
        """Split into ``(train, holdout)`` datasets by fraction.

        Args:
            train: Fraction (0..1) of examples assigned to the training split.
            seed: Seed for the optional shuffle (reproducible splits).
            shuffle: Shuffle before splitting (recommended for ordered data).
            stratify_by: Keep each group's share the same on both sides. A
                metadata key (``"category"``) or a callable
                ``Example -> hashable``. The hold-out is the size a plain
                split would give it, shared between the groups in proportion
                (largest remainder), so a common category is not over- or
                under-represented by the luck of the shuffle. A group too
                small to earn a whole row may still get none.
                ``None`` (default) is a plain split.
            group_by: Never separate rows that share a key: a metadata key
                or a callable ``Example -> hashable``, such as
                ``lambda e: e.inputs`` to keep repeated inputs on one side.
                Whole groups fill the training side in shuffled order, so
                the sizes can differ slightly from a plain split; with
                every group a single row the result is the plain split.
                Cannot be combined with ``stratify_by``.
        """
        if not 0.0 <= train <= 1.0:
            raise ValueError("train fraction must be between 0 and 1")
        if group_by is not None and stratify_by is not None:
            raise ValueError("split() takes stratify_by or group_by, not both")
        source = self.shuffled(seed) if shuffle else self
        if group_by is not None:
            return split_whole_groups(source, train, group_by)
        if stratify_by is None:
            cut = int(round(len(source) * train))
            return source[:cut], source[cut:]  # type: ignore[return-value]
        return split_stratified(source, train, stratify_by)

    def folds(
        self,
        k: int = 5,
        *,
        seed: int | None = None,
        stratify_by: str | Any = None,
        group_by: str | Any = None,
    ) -> list[tuple[GoldenDataset, GoldenDataset]]:
        """``k`` cross-validation splits: ``[(train, test), ...]``.

        Every row is in exactly one ``test`` part, and each ``train`` part is
        the rest. Rows are shuffled with ``seed`` first; with ``stratify_by``
        (a metadata key or a callable, as in :meth:`split`) each group is
        dealt across the folds in turn so every fold sees every group. With
        ``group_by`` rows sharing a key always land in the same fold.
        """
        splits: list[tuple[GoldenDataset, GoldenDataset]] = []
        for test in self.fold_indices(k, seed=seed, stratify_by=stratify_by, group_by=group_by):
            tested = set(test)
            rest = GoldenDataset(e for i, e in enumerate(self._examples) if i not in tested)
            splits.append((rest, GoldenDataset(self._examples[i] for i in test)))
        return splits

    def fold_indices(
        self,
        k: int = 5,
        *,
        seed: int | None = None,
        stratify_by: str | Any = None,
        group_by: str | Any = None,
    ) -> list[list[int]]:
        """The row indices of each of ``k`` test folds (see :meth:`folds`).

        With ``group_by`` each group goes whole to the fold with the fewest
        rows so far (the earliest on a tie), which is the plain round robin
        when every group is a single row. Raises :class:`ValueError` when
        there are fewer groups than folds.
        """
        n = len(self._examples)
        if isinstance(k, bool) or not isinstance(k, int) or k < 2:
            raise ValueError(f"k must be an integer of at least 2, got {k!r}")
        if k > n:
            raise ValueError(f"cannot cut {n} row(s) into {k} folds")
        order = list(range(n))
        random.Random(seed).shuffle(order)
        if stratify_by is not None:
            groups = group_indices(self._examples, order, stratify_by)
            order = [index for members in groups for index in members]
        folds: list[list[int]] = [[] for _ in range(k)]
        if group_by is None:
            for position, index in enumerate(order):
                folds[position % k].append(index)
            return [sorted(fold) for fold in folds]
        together = group_indices(self._examples, order, group_by)
        if len(together) < k:
            raise ValueError(
                f"cannot cut {n} row(s) into {k} folds without splitting a group: "
                f"there are only {len(together)} distinct group(s)"
            )
        for members in together:

            min(folds, key=len).extend(members)
        return [sorted(fold) for fold in folds]

    def fingerprint(self) -> str:
        """A short, stable hash of the rows (inputs, expected, metadata), in order.

        Two datasets with the same fingerprint hold the same rows in the same
        order, so a measurement made against one is a measurement of the
        other. Used to key persisted evaluations (an optimizer's
        ``checkpoint_path``). Values that are not JSON-serialisable contribute
        their ``repr``.
        """
        digest = hashlib.sha256()
        for example in self._examples:
            digest.update(stable([example.inputs, example.expected, example.metadata]).encode())
            digest.update(b"\x00")
        return digest.hexdigest()[:16]

    def duplicates(self) -> list[list[int]]:
        """Groups of row indices that share the same input and expected output.

        A duplicated row is counted twice in every score, and a pair that lands
        on both sides of a train/hold-out split makes the hold-out no longer
        unseen. Returns only groups of two or more, in first-appearance order.
        """
        seen: dict[str, list[int]] = {}
        for index, example in enumerate(self._examples):
            seen.setdefault(stable([example.inputs, example.expected]), []).append(index)
        return [indices for indices in seen.values() if len(indices) > 1]

    def overlap(self, other: GoldenDataset) -> list[int]:
        """Indices of ``other``'s rows whose *input* also appears in this dataset."""
        mine = {stable(example.inputs) for example in self._examples}
        return [i for i, example in enumerate(other) if stable(example.inputs) in mine]

    def sample(self, n: int, *, seed: int | None = None) -> GoldenDataset:
        """Return a random subset of up to ``n`` examples (without replacement)."""
        if n >= len(self._examples):
            return GoldenDataset(self._examples)
        chosen = random.Random(seed).sample(self._examples, n)
        return GoldenDataset(chosen)

    def filter(self, predicate) -> GoldenDataset:
        """Return a new dataset keeping examples for which ``predicate`` is true."""
        return GoldenDataset(ex for ex in self._examples if predicate(ex))

    def to_records(self) -> list[dict[str, Any]]:
        """Serialise to a list of plain dicts (round-trips through ``from_list``)."""
        records: list[dict[str, Any]] = []
        for ex in self._examples:
            record: dict[str, Any] = {"inputs": ex.inputs, "expected": ex.expected}
            if ex.metadata:
                record["metadata"] = dict(ex.metadata)
            records.append(record)
        return records


def split_whole_groups(
    source: GoldenDataset, train: float, group_by: str | Any
) -> tuple[GoldenDataset, GoldenDataset]:
    """Split ``source`` without separating a group: whole groups fill the training side in turn."""
    cut = int(round(len(source) * train))
    training: list[Example] = []
    holdout: list[Example] = []
    for members in group_rows(source, group_by):
        side = training if len(training) + len(members) <= cut else holdout
        side.extend(members)
    return GoldenDataset(training), GoldenDataset(holdout)


def split_stratified(
    source: GoldenDataset, train: float, stratify_by: str | Any
) -> tuple[GoldenDataset, GoldenDataset]:
    """Split ``source`` so each ``stratify_by`` group keeps its share on both sides."""
    groups = group_rows(source, stratify_by)
    total_held = len(source) - int(round(len(source) * train))
    take = held_out_counts([len(members) for members in groups], train, total_held)
    kept: list[Example] = []
    held: list[Example] = []
    for members, count in zip(groups, take, strict=True):
        cut = len(members) - count
        kept.extend(members[:cut])
        held.extend(members[cut:])
    return GoldenDataset(kept), GoldenDataset(held)


def held_out_counts(sizes: list[int], train: float, total_held: int) -> list[int]:
    """How many rows of each group go to the hold-out, by largest-remainder apportionment.

    The hold-out has ``total_held`` rows, the size a plain split would give
    it, and each group's share of it is as close to proportional as whole
    rows allow. Rounding each group on its own does neither: a hundred
    categories of two rows at ``train=0.75`` all round to "keep both", and the
    hold-out comes out empty. Ties go to the group met first in the shuffle.
    """
    ideal = [size * (1.0 - train) for size in sizes]
    take = [min(size, int(share + 1e-9)) for size, share in zip(sizes, ideal, strict=True)]
    spare = total_held - sum(take)
    by_remainder = sorted(range(len(sizes)), key=lambda i: ideal[i] - take[i], reverse=True)
    for i in by_remainder:
        if spare <= 0:
            break
        if take[i] < sizes[i]:
            take[i] += 1
            spare -= 1
    return take


__all__ = ["Example", "GoldenDataset"]
