"""Text normalisation and log escaping shared by the firewall and the detector.

Both controls match patterns against untrusted text and both store snippets of
it, so both need the same two answers: what a string *means* once every
spelling trick is folded away, and how to store a piece of it without letting
it rewrite the log it lands in. Two implementations of either answer drift --
the detector folded four invisible code points while the firewall folded none
-- so they live here once.

Nothing in this module raises on any ``str``: it runs on attacker text in the
hot path of every request.
"""

from __future__ import annotations

import functools
import itertools
import re
import sys
import unicodedata
from typing import Literal

from adapt_agent.security._deadline import check_deadline

#: Control characters a reader never sees, but not whitespace or line breaks (see fold_for_matching).
_INVISIBLE_CONTROL_RE = re.compile("[\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f]")

#: Letters (``Lo``) that render as nothing: the Hangul fillers, the classic blank-name trick.
_IGNORABLE_LETTERS = frozenset({0x115F, 0x1160, 0x3164, 0xFFA0})

#: The tag block and the variation selectors supplement: all of U+E0000-U+E0FFF is ignorable.
_TAG_PLANE_START, _TAG_PLANE_END = 0xE0000, 0xE0FFF
#: Tag characters that shadow printable ASCII one-for-one (see decode_tag_block).
_TAG_ASCII_RE = re.compile("[\U000e0020-\U000e007e]")
_TAG_ASCII_OFFSET = 0xE0000


def is_invisible(char: str) -> bool:
    """Whether ``char`` is presentation a reader cannot see.

    Every format character (``Cf``: soft hyphen, word joiner, the bidi marks
    and overrides, zero-width space and joiners, the tag block), every
    combining mark (``Mn``/``Me``: a combining grapheme joiner, the variation
    selectors, an accent stacked on a letter), and the default-ignorable
    letters. A rule by category rather than a list, because the list held four
    code points and the other 2,164 each split a keyword unseen.
    """
    code = ord(char)
    if _TAG_PLANE_START <= code <= _TAG_PLANE_END or code in _IGNORABLE_LETTERS:
        return True
    return unicodedata.category(char) in ("Cf", "Mn", "Me")


#: Latin look-alikes, mapped to the Latin letter a reader takes them for (see fold_word).
_HOMOGLYPHS = str.maketrans(
    {
        # Latin phonetic and small-capital letters, and the dotless i and j: NFKC leaves these alone.
        "\u0251": "a",
        "\u1d00": "a",
        "\u0299": "b",
        "\u1d04": "c",
        "\u1d05": "d",
        "\u1d07": "e",
        "\u0261": "g",
        "\u0262": "g",
        "\u029c": "h",
        "\u0269": "i",
        "\u026a": "i",
        "\u0131": "i",
        "\u0237": "j",
        "\u1d0a": "j",
        "\u1d0b": "k",
        "\u029f": "l",
        "\u1d0d": "m",
        "\u0274": "n",
        "\u1d0f": "o",
        "\u1d18": "p",
        "\u0280": "r",
        "\ua731": "s",
        "\u1d1b": "t",
        "\u1d1c": "u",
        "\u1d20": "v",
        "\u1d21": "w",
        "\u028f": "y",
        "\u1d22": "z",
        # Armenian
        "\u0570": "h",
        "\u0578": "n",
        "\u0585": "o",
        "\u057d": "u",
        # Cyrillic palochka
        "\u04cf": "l",
        "\u04c0": "I",
        # Cherokee capitals that pass for Latin letters; their small forms are added below.
        "\u13aa": "A",
        "\u13f4": "B",
        "\u13df": "C",
        "\u13a0": "D",
        "\u13ac": "E",
        "\u13c0": "G",
        "\u13f3": "G",
        "\u13bb": "H",
        "\u13c6": "I",
        "\u13ab": "J",
        "\u13e6": "K",
        "\u13de": "L",
        "\u13b7": "M",
        "\u13e2": "P",
        "\u13a1": "R",
        "\u13d2": "R",
        "\u13da": "S",
        "\u13d5": "S",
        "\u13a2": "T",
        "\u13d9": "V",
        "\u13e4": "V",
        "\u13b3": "W",
        "\u13d4": "W",
        "\u13c3": "Z",
        "\u13cf": "b",
        "\u13e7": "d",
        "\u13c2": "h",
        "\u13a5": "i",
        "\u13a9": "y",
        # Cyrillic lower case
        "\u0430": "a",
        "\u0441": "c",
        "\u0501": "d",
        "\u0435": "e",
        "\u04bb": "h",
        "\u0456": "i",
        "\u0458": "j",
        "\u043a": "k",
        "\u043e": "o",
        "\u0440": "p",
        "\u051b": "q",
        "\u0455": "s",
        "\u051d": "w",
        "\u0445": "x",
        "\u0443": "y",
        "\u04af": "y",
        # Cyrillic upper case
        "\u0410": "A",
        "\u0412": "B",
        "\u0421": "C",
        "\u0415": "E",
        "\u04ba": "H",
        "\u041d": "H",
        "\u0406": "I",
        "\u0408": "J",
        "\u041a": "K",
        "\u041c": "M",
        "\u041e": "O",
        "\u0420": "P",
        "\u051a": "Q",
        "\u0405": "S",
        "\u0422": "T",
        "\u051c": "W",
        "\u0425": "X",
        "\u0423": "Y",
        # Greek lower case
        "\u03b1": "a",
        "\u03b9": "i",
        "\u03ba": "k",
        "\u03bd": "v",
        "\u03bf": "o",
        "\u03c1": "p",
        "\u03c5": "u",
        "\u03c7": "x",
        # Greek upper case
        "\u0391": "A",
        "\u0392": "B",
        "\u0395": "E",
        "\u0397": "H",
        "\u0399": "I",
        "\u039a": "K",
        "\u039c": "M",
        "\u039d": "N",
        "\u039f": "O",
        "\u03a1": "P",
        "\u03a4": "T",
        "\u03a5": "Y",
        "\u03a7": "X",
        "\u0396": "Z",
    }
)
# A Cherokee capital lowercases to a small form that reads the same way.
_HOMOGLYPHS.update(
    {
        ord(chr(code).lower()): latin.lower()
        for code, latin in list(_HOMOGLYPHS.items())
        if 0x13A0 <= code <= 0x13F5 and chr(code).lower() != chr(code)
    }
)
_HOMOGLYPH_CHARS = "".join(chr(code) for code in _HOMOGLYPHS)
_ONLY_HOMOGLYPHS_RE = re.compile(f"[{_HOMOGLYPH_CHARS}]+")
#: Shortest word folded for being spelled from look-alikes alone (see fold_word).
_MIN_WHOLE_WORD_FOLD = 2
_HOMOGLYPH_RE = re.compile(f"[{_HOMOGLYPH_CHARS}]")
#: A word: letters only, so a digit or an underscore ends it (see fold_word for why not one pattern).
_WORD_RE = re.compile(r"[^\W\d_]+")
_ASCII_LETTER_RE = re.compile("[A-Za-z]")


def fold_word(match: re.Match[str]) -> str:
    """Fold the look-alikes in one word, if the word is a disguise.

    ``\u0456gn\u043er\u0435`` mixes Latin ``g``, ``n`` and ``r`` with Cyrillic ``\u0456``, ``\u043e``
    and ``\u0435``: no language spells a word that way, so it is a disguise and
    reads as ``ignore``. ``\u0438\u0433\u043d\u043e\u0440\u0438\u0440\u0443\u0439`` is Russian and stays Russian -- folding
    a whole-script word would turn every Cyrillic sentence into a mixed-script
    jumble and invent matches in it.

    A word of two or more letters (:data:`_MIN_WHOLE_WORD_FOLD`) spelled from
    look-alikes *only* is folded too. ``\u0455\u03c5\u0501\u043e`` has no Latin letter in it and
    reads as ``sudo``; requiring one let any keyword that the table can spell
    whole through untouched. The cost is that a short genuine word which
    happens to use only these letters (Russian ``\u043e\u0441\u0430``) is matched as its
    Latin look-alike, which is the direction a matcher should err in. Two
    letters is the shortest: the phrases a rule matches
    are full of them ("pay *no* attention", "note *to AI*", "act *as*"), and
    at three every one of those was a way round the rule. A single letter
    (``\u0430``, Russian for "and") is left alone: it is among the commonest
    words in the language and spells nothing by itself.

    :data:`_HOMOGLYPHS` covers Cyrillic, Greek, Armenian, Cherokee and the
    Latin phonetic blocks, deliberately small and reviewable: only glyphs that
    are indistinguishable from the Latin letter in ordinary fonts. It is a
    table, not the Unicode confusables data (UTS #39), so a spelling built from
    a look-alike it does not list is not folded. From Cherokee it takes every
    letter that passes for a Latin one: the capital-shaped ones, and five
    drawn like a Latin *small* letter (i, y, h, b, d). Nothing in the script
    passes for N, O or U, and the two digit look-alikes (U+13CE "4", U+13EE
    "6") are not letters to fold.

    Words are found by :data:`_WORD_RE` and tested here, deliberately not by
    one pattern for "a word that contains a look-alike":
    ``[^\\W\\d_]*[X][^\\W\\d_]*`` backtracks across the whole of a long word that
    has none, from every start position, and 48,000 letters took most of a
    minute.
    """
    word = match.group()
    if _HOMOGLYPH_RE.search(word) is None:
        return word
    if _ASCII_LETTER_RE.search(word) is None and (
        len(word) < _MIN_WHOLE_WORD_FOLD or _ONLY_HOMOGLYPHS_RE.fullmatch(word) is None
    ):
        return word
    return word.translate(_HOMOGLYPHS)


@functools.lru_cache(maxsize=1)
def invisible_table() -> dict[int, None]:
    """Every invisible code point, as a :meth:`str.translate` deletion table.

    Built once, on the first text that is not ASCII: asking
    :func:`is_invisible` per character made text in any other script eight
    times slower to scan than English, and a ligature-heavy input slower still.
    """
    return {code: None for code in range(0x80, sys.maxunicode + 1) if is_invisible(chr(code))}


#: Longest piece :func:`fold_for_matching` folds in one go, reading the scan deadline between pieces.
_FOLD_CHUNK = 65_536
#: Where a long text may be cut without changing what folding makes of it (see fold_pieces).
_SAFE_CUTS = (" ", "\n")


def fold_pieces(text: str) -> list[str]:
    """``text`` cut into pieces of about :data:`_FOLD_CHUNK`, each at a safe cut.

    A piece ends just before the first space or line feed at or after the
    chunk size, so the pieces fold independently and join to exactly what
    folding the whole would give. Text with no such character past a cut --
    megabytes of one unbroken token -- stays one piece.

    Everything the fold does is local to a word or to a base character and its
    marks, and neither spans an ASCII space or line feed: both are starters no
    composition takes as its second character (checked over all of Unicode in
    ``tests/test_security_deadline.py``), and both end a word.
    """
    pieces: list[str] = []
    start = 0
    size = len(text)
    # Next of each cut character from the search position; -1 once none, so it is searched once.
    nearest = [0] * len(_SAFE_CUTS)
    while size - start > _FOLD_CHUNK:
        floor = start + _FOLD_CHUNK
        cut = -1
        for index, char in enumerate(_SAFE_CUTS):
            if 0 <= nearest[index] < floor:
                nearest[index] = text.find(char, floor)
            if nearest[index] >= 0 and (cut < 0 or nearest[index] < cut):
                cut = nearest[index]
        if cut < 0:
            break
        pieces.append(text[start:cut])
        start = cut
    pieces.append(text[start:])
    return pieces


#: Combining marks in a row that :func:`normalized` sorts itself (UAX #15: real text has 30 at most).
_LONG_MARK_RUN = 64
#: Below U+10000, the characters that are no marks themselves but are spelled out as marks.
_SPELLED_AS_MARKS = "\u0f73\u0f75\u0f81\uff9e\uff9f"


@functools.lru_cache(maxsize=1)
def long_mark_run() -> re.Pattern[str]:
    """What finds a long run of combining marks, and skips ordinary text quickly.

    From U+10000 on it takes any character for a mark. The marks up there are
    scattered, and naming each one makes the search thirty times slower.
    """
    marks = "".join(filter(unicodedata.combining, map(chr, range(0x300, 0x10000))))
    mark = f"[{marks}{_SPELLED_AS_MARKS}\U00010000-\U0001ffff]"
    # The first one stands apart so that the search can skip straight to it.
    return re.compile(f"{mark}{mark}{{{_LONG_MARK_RUN - 1},}}")


def in_mark_order(chars: str) -> str:
    """``chars``, already spelled out, with each run of marks sorted by combining class."""
    runs = itertools.groupby(chars, key=lambda char: unicodedata.combining(char) > 0)
    return "".join(char for _, run in runs for char in sorted(run, key=unicodedata.combining))


def normalized(form: Literal["NFC", "NFKC", "NFKD"], text: str) -> str:
    """:func:`unicodedata.normalize`, in linear time on every Python.

    Normalizing puts the marks behind a letter in the order of their combining
    class. A Python without the fix for CVE-2026-3276 moves each one there a
    place at a time: 40,000 accents took seconds, in one call that no scan
    deadline can interrupt. A long run is therefore spelled out and sorted here
    first. Normalizing does the same with it, so the result does not change, and
    finds nothing left to move.
    """
    spelling: Literal["NFD", "NFKD"] = "NFKD" if "K" in form else "NFD"

    def sort(run: re.Match[str]) -> str:
        return in_mark_order("".join(unicodedata.normalize(spelling, char) for char in run[0]))

    return unicodedata.normalize(form, long_mark_run().sub(sort, text))


def fold(text: str) -> str:
    """:func:`fold_for_matching` for one piece that is not ASCII."""
    decomposed = normalized("NFKD", text)
    visible = decomposed.translate(invisible_table())
    composed = normalized("NFKC", visible)
    if _HOMOGLYPH_RE.search(composed) is None:
        return composed
    return _WORD_RE.sub(fold_word, composed)


def fold_for_matching(text: str) -> str:
    """``text`` as a reader sees it, for pattern matching. Case and spacing kept.

    Compatibility forms folded (NFKC: full-width letters, mathematical
    alphanumerics, ligatures), invisible characters removed (see
    :func:`is_invisible`), combining marks dropped so ``pr\u00e9vious`` and
    ``i\u0307gnore`` read as their bare letters, and the look-alikes in
    :data:`_HOMOGLYPHS` folded inside words that mix them with Latin letters or
    are spelled from them entirely.

    The marks are removed from the *decomposed* text and the result recomposed:
    NFKC alone composes ``e`` + U+0301 into ``\u00e9``, which no ASCII pattern
    matches, so stripping after composition missed every accent an attacker
    stacked on a letter. Folding accents also folds genuine accented text --
    ``caf\u00e9`` matches ``cafe`` -- which is the intended direction for a matcher,
    and applies to both sides because a custom signature goes through here too.

    Control characters a reader never sees are stripped first: ``ig\\x1bnore``
    renders as ``ignore`` in most viewers and a NUL renders as nothing, so
    leaving either in place split a keyword invisibly. Whitespace and line
    breaks (``\\t``, ``\\n``, ``\\x0b``, ``\\x0c``, ``\\r``, ``\\x1c``-``\\x1f``,
    ``\\x85``) are structure, and the callers decide what to do with those.

    ASCII text skips everything but the control strip: it has nothing to fold,
    and that keeps the cost of the common case to a single C-level scan. Text
    longer than :data:`_FOLD_CHUNK` is folded in pieces cut where a cut cannot
    change the result, and the scan deadline (if one is in force) is read
    between them.

    Raises:
        ScanDeadlineExceeded: only inside a
            :func:`~adapt_agent.security._deadline.scan_deadline` block whose
            budget ran out.
    """
    text = _INVISIBLE_CONTROL_RE.sub("", text)
    if text.isascii():
        return text
    if len(text) <= _FOLD_CHUNK:
        return fold(text)
    folded: list[str] = []
    for piece in fold_pieces(text):
        check_deadline()
        folded.append(piece if piece.isascii() else fold(piece))
    return "".join(folded)


#: How many times its written length uncapped text may grow under NFKC (see expansion_limit).
MAX_EXPANSION_FACTOR = 4
MIN_EXPANSION_GUARD = 65_536
#: How much of the text one probe of :func:`nfkc_length_exceeds` normalizes.
_NFKC_PROBE = 8_192
#: How far normalising two probes apart can differ from joined: a base plus marks (three in Greek).
_NFKC_JOIN_SLACK = 8


def nfkc_length_exceeds(text: str, limit: int) -> bool:
    """Whether ``text`` is longer than ``limit`` characters once NFKC-normalized.

    The exact answer, without normalizing all of a text that expands far past
    the limit: the text is normalized a probe at a time and the count stops as
    soon as it is over. A megabyte of U+FDFA costs one probe, not eighteen
    megabytes of output. Only a total within a few characters of the limit --
    where a composition across a probe boundary could decide it -- is settled
    by normalizing the whole, and such a text is by then known not to expand
    much.

    Raises:
        ScanDeadlineExceeded: only inside a
            :func:`~adapt_agent.security._deadline.scan_deadline` block whose
            budget ran out.
    """
    if text.isascii():
        return len(text) > limit
    total = 0
    slack = 0
    for start in range(0, len(text), _NFKC_PROBE):
        check_deadline()
        total += len(normalized("NFKC", text[start : start + _NFKC_PROBE]))
        if total - slack > limit:
            return True
        slack += _NFKC_JOIN_SLACK
    if total + slack <= limit:
        return False
    return len(normalized("NFKC", text)) > limit


def expansion_limit(text: str, max_content_length: int | None) -> int:
    """The longest normalized form ``text`` may have: the cap, or the expansion guard.

    A compatibility character can stand for many: U+FDFA is eighteen
    characters once normalized, so text under a length cap as written can be
    eighteen times the work for everything that reads the normalized form.
    Text with no cap is still refused when its normalized form is more than
    :data:`MAX_EXPANSION_FACTOR` times its written length *and* longer than
    :data:`MIN_EXPANSION_GUARD`: no ordinary document is built from ligatures
    alone (a page of squared Katakana, the densest real case, is a factor of
    about four and never that long).
    """
    if max_content_length is not None:
        return max_content_length
    return max(MIN_EXPANSION_GUARD, MAX_EXPANSION_FACTOR * len(text))


_WHITESPACE_RE = re.compile(r"\s+")


def normalize_for_matching(text: str) -> str:
    """:func:`fold_for_matching`, then every whitespace run collapsed to one space.

    What the firewall's ``normalize`` option matches against. Case is kept --
    a blocked pattern states its own case-sensitivity with ``(?i)`` -- and so
    are the ends of the string, so ``^`` and ``$`` keep meaning what the
    pattern's author wrote.
    """
    return _WHITESPACE_RE.sub(" ", fold_for_matching(text))


def decode_tag_block(text: str) -> str:
    """The ASCII a run of Unicode tag characters spells, or ``""``.

    U+E0020-U+E007E shadow printable ASCII one-for-one and render as nothing,
    so ``Summarise this.`` followed by tags can carry an entire instruction no
    reviewer sees. Stripping them (which :func:`fold_for_matching` does) closes
    the *insertion* trick; this recovers the *smuggled sentence* so it can be
    scanned on its own.
    """
    if text.isascii():
        return ""
    return "".join(chr(ord(char) - _TAG_ASCII_OFFSET) for char in _TAG_ASCII_RE.findall(text))


#: Characters a log line must never carry raw (see escape_for_log).
_LOG_UNSAFE_RE = re.compile(
    "[\x00-\x1f\x7f-\x9f\u2028\u2029"  # Cc, Zl, Zp
    "\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]"  # bidi marks, embeddings, overrides, isolates
)
_NAMED_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


def escaped(char: str) -> str:
    """How one character is written into a log."""
    named = _NAMED_ESCAPES.get(char)
    if named is not None:
        return named
    if _LOG_UNSAFE_RE.match(char) is None:
        return char
    code = ord(char)
    return f"\\x{code:02x}" if code <= 0xFF else f"\\u{code:04x}"


def escape_for_log(text: str, max_length: int) -> str:
    """``text`` with every log-unsafe character escaped, at most ``max_length`` long.

    Bounded *after* escaping, and never in the middle of an escape: cutting
    ``\\x1b`` to ``\\x1`` would leave a dangling sequence a downstream parser
    reads as something else. The input is sliced to ``max_length`` first --
    escaping never shortens text, so nothing past that point can be kept --
    which bounds the work on a huge input to the size of the result.

    A backslash already in the text is left alone. That makes the escaping
    lossy rather than reversible, which is fine for a snippet that exists to be
    read; what it must never do is let the text start a new log line.

    Escaped: every C0/C1 control (``Cc``, which includes ESC, the vertical
    tab, form feed, NEL and the file, group and record separators that
    :meth:`str.splitlines` honours), the line and paragraph separators
    (``Zl``/``Zp``), and the bidi embeddings, overrides and isolates, which
    reorder what a terminal shows without changing a byte a grep sees.
    Escaping only ``\\n`` and ``\\r`` left nine more line breaks and raw
    terminal escape sequences in stored snippets.
    """
    if max_length <= 0:
        return ""
    bounded = text[:max_length]
    if _LOG_UNSAFE_RE.search(bounded) is None:
        return bounded
    pieces: list[str] = []
    used = 0
    for char in bounded:
        piece = escaped(char)
        if used + len(piece) > max_length:
            break
        pieces.append(piece)
        used += len(piece)
    return "".join(pieces)


__all__ = [
    "MAX_EXPANSION_FACTOR",
    "MIN_EXPANSION_GUARD",
    "decode_tag_block",
    "escape_for_log",
    "expansion_limit",
    "fold_for_matching",
    "nfkc_length_exceeds",
    "normalize_for_matching",
]
