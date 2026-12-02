"""Shared helpers for the pre-commit source audits.

The audit scripts are line/token heuristics over Rust source; before scanning
they neutralize the surfaces that would otherwise produce false matches or
corrupt brace counting — comments, string / char literal contents, and
`#[cfg(test)]` modules. These helpers are shared so the behavior stays
identical across audits and is fixed in one place.

[`strip_noncode`] blanks comment and string / char-literal *content* (keeping
newlines so line numbers stay stable, and keeping structural braces that live
in real code) in a single left-to-right pass, so a `//` inside a string or a
`{` inside a `"{"` literal no longer derails the downstream scans.
"""

import re
from pathlib import Path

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

# Test code lives only on these paths, so a path filter excludes it from a
# search over the source tree. The audits skip them, and the
# test-code-in-test-paths hook keeps test code from appearing anywhere else.
TEST_DIRS = frozenset({"tests", "test_fixtures"})
TEST_FILES = frozenset({"tests.rs", "test_util.rs"})


def is_test_path(path: Path, root: Path) -> bool:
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
        if raw and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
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
                j = src.find("'", i + 2)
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


def _match_block(src: str, brace_start: int) -> int:
    """Return the index just past the `}` matching the `{` at brace_start."""
    depth = 0
    k = brace_start
    while k < len(src):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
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
            i = _match_block(src, mm.end() - 1)
        else:
            i = m.end()
    return "".join(out)
