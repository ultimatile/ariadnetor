"""Shared helpers for the pre-commit source audits.

The audit scripts are line/token heuristics over Rust source; before scanning
they neutralize the surfaces that would otherwise produce false matches or
corrupt brace counting — comments and string / char literal contents, and,
for the audits that need it, `#[cfg(test)]` modules. These helpers are shared
so the behavior stays identical across audits and is fixed in one place.

[`strip_noncode`] blanks comment and string / char-literal *content* (keeping
newlines so line numbers stay stable, and keeping structural braces that live
in real code) in a single left-to-right pass, so a `//` inside a string or a
`{` inside a `"{"` literal does not derail the downstream scans.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePath

REPO = Path(__file__).resolve().parent.parent


def line_of(src: str, offset: int) -> int:
    """The 1-based line of `offset` in `src`."""
    return src.count("\n", 0, offset) + 1


def report(header: str, violations: list[str], footer: str | None = None) -> int:
    """Print the violations under `header`; the exit status they call for."""
    if not violations:
        return 0
    print(header)
    for v in violations:
        print(f"  {v}")
    if footer:
        print(footer)
    return 1


TEST_DIRS = frozenset({"tests", "test_fixtures"})
TEST_FILES = frozenset({"tests.rs", "test_util.rs"})


def is_test_path(path: PurePath, root: PurePath) -> bool:
    """Whether `path` is on a test path, judged below `root`.

    Only the components below `root` count: judged on an absolute path, a
    checkout that itself sits under a directory named `tests` would have every
    file excluded.
    """
    rel = path.relative_to(root)
    return rel.name in TEST_FILES or not TEST_DIRS.isdisjoint(rel.parts[:-1])


_CFG_TEST_ATTR = re.compile(r"#\[cfg\(test\)\]")
# `#[cfg(test)] mod name {` — allow an optional visibility (`pub`, `pub(crate)`)
# and a raw identifier (`r#name`) before the brace.
_MOD_OPEN = re.compile(r"\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(?:r#)?\w+\s*\{")


# The opening of a raw string literal; group 1 holds its hashes. `r#name` (a raw
# identifier) does not match, since a `"` must follow the hashes.
_RAW_STRING_OPEN = re.compile(r'[bc]?r(#*)"')


def _blank(span: str) -> str:
    """Replace a span with spaces, preserving newlines for line numbering."""
    return "".join(c if c == "\n" else " " for c in span)


def strip_noncode(src: str) -> str:
    """Blank comment and string / char-literal content; keep code structure.

    Handles line comments, nested block comments, double-quoted strings, raw
    strings (`r"…"`, `r#"…"#`, with a `b` or `c` prefix too), which read no
    escapes and close only at `"` followed by their opening hashes, and char
    literals distinguished from lifetimes. `#[cfg(test)] mod` excision runs
    separately via [`strip_cfg_test_mods`] on the output of this pass.
    """
    out = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        raw = _RAW_STRING_OPEN.match(src, i)
        if raw:
            close = '"' + "#" * len(raw.group(1))
            j = src.find(close, raw.end())
            j = n if j == -1 else j + len(close)
            out.append(_blank(src[i:j]))
            i = j
        elif c == "/" and nxt == "/":
            j = src.find("\n", i)
            j = n if j == -1 else j
            out.append(_blank(src[i:j]))
            i = j
        elif c == "/" and nxt == "*":
            depth, j = 0, i
            while j < n:
                if src[j] == "/" and j + 1 < n and src[j + 1] == "*":
                    depth += 1
                    j += 2
                elif src[j] == "*" and j + 1 < n and src[j + 1] == "/":
                    depth -= 1
                    j += 2
                    if depth == 0:
                        break
                else:
                    j += 1
            out.append(_blank(src[i:j]))
            i = j
        elif c == '"':
            j = i + 1
            while j < n:
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(_blank(src[i:j]))
            i = j
        elif c == "'":
            # Char literal vs lifetime: `'\n'` / `'x'` are literals (blank their
            # content so an enclosed `{`/`"` cannot leak); `'a` is a lifetime.
            if nxt == "\\":
                # the escaped character itself may be a `'`, so the closing
                # quote is searched for after it
                j = src.find("'", i + 3)
                j = n if j == -1 else j + 1
                out.append(_blank(src[i:j]))
                i = j
            elif i + 2 < n and src[i + 2] == "'":
                out.append(_blank(src[i : i + 3]))
                i += 3
            else:
                out.append(c)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def match_close(src: str, start: int, open_: str = "{", close: str = "}") -> int:
    """Return the index just past the `close` matching the `open_` at `start`.

    An `open_` at `start` that never closes yields `len(src)`. Run it on
    [`strip_noncode`] output so a bracket inside a string / char literal cannot
    unbalance the match.
    """
    if src[start : start + 1] != open_:
        raise ValueError(f"match_close: no {open_!r} at offset {start}")
    depth = 0
    k = start
    while k < len(src):
        if src[k] == open_:
            depth += 1
        elif src[k] == close:
            depth -= 1
            if depth == 0:
                return k + 1
        k += 1
    return k


def strip_cfg_test_mods(src: str) -> str:
    """Remove `#[cfg(test)] mod name { ... }` blocks (brace-matched).

    Run on the output of [`strip_noncode`] so braces inside string / char
    literals cannot unbalance the match. A bare `#[cfg(test)]` on something
    other than a `mod` only has its attribute dropped; the item itself stays.
    """
    out = []
    i = 0
    while i < len(src):
        m = _CFG_TEST_ATTR.search(src, i)
        if not m:
            out.append(src[i:])
            break
        out.append(src[i : m.start()])
        mm = _MOD_OPEN.match(src, m.end())
        if mm:
            i = match_close(src, mm.end() - 1)
        else:
            i = m.end()
    return "".join(out)
