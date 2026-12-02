#!/usr/bin/env python3
"""Audit: test code lives only on the test paths.

A search over the source tree drops test code with a path filter such as
`rg -g '!**/tests/**' -g '!**/tests.rs' -g '!**/test_util.rs'
-g '!**/test_fixtures/**'`. That works only if no test code sits anywhere
else, and `rg` knows nothing of `#[cfg(test)]`, so this audit keeps it off
every other path. The test paths are `audit_common.TEST_DIRS` and
`audit_common.TEST_FILES`.

Every tracked `.rs` file is scanned, test paths included, after comments and
string contents are blanked. An item's predicate is the conjunction of its
`cfg` attributes. It is *test-only* when it is false in every assignment with
`test` off and true in some with `test` on, and *enabled by test* when some
assignment makes it true with `test` on and false with `test` off; both are
read off its truth table. So `cfg(all(test, feature = "x"))` is test-only,
`cfg(any(test, feature = "x"))` is enabled by test without being test-only,
and `cfg(not(test))` and `cfg(false)` are neither.

Outside the test paths:

- **A**: an attribute whose path ends in `test` (`#[test]`, `#[x::test]`) is
  rejected.
- **B**: a test-only item is rejected, unless it is an out-of-line
  `mod NAME;` that rule C accepts.
- **C**: an out-of-line `mod NAME;` enabled by test must be declared at file
  level without `#[path]` and resolve to a tracked file on a test path. One
  not enabled by test, declared at file level without `#[path]`, must not
  resolve to a test path; with `#[path]` it is not judged, so a bench may load
  a shared fixture from `tests/`.

On the test paths:

- **D**: a file-level `mod NAME;` must not load a file off the test paths,
  whether the module-path rule or a `#[path]` names it.

A module file is resolved by the Rust module-path rule: `B/NAME.rs` or
`B/NAME/mod.rs`, where `B` is the declaring file's directory for a crate root
(from `cargo metadata`) or a `mod.rs`, and that directory plus the file's
stem otherwise. A file loaded through `#[path]` gets the same treatment,
although rustc resolves its children beside it.

This is a heuristic for the test code this repository writes: `#[test]`, and
items gated by `cfg` predicates over `test` and features. Other forms, such
as attributes inside `cfg_attr`, remain review territory, as do doctests and
test substrate gated by a feature alone.
"""

from __future__ import annotations

import itertools
import json
import posixpath
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from audit_common import (
    REPO,
    TEST_DIRS,
    TEST_FILES,
    is_test_path,
    line_of,
    match_close,
    report,
    strip_noncode,
)

# --- attribute tokens -------------------------------------------------------

_TOKEN = re.compile(
    r"""
    (?P<ws>\s+|//[^\n]*|/\*.*?\*/)
    | (?P<str>[bc]?r(?P<h>\#*)".*?"(?P=h) | [bc]?"(?:\\.|[^"\\])*")
    | (?P<ident>(?:r\#)?[A-Za-z_]\w*)
    | (?P<punct>::|.)
    """,
    re.DOTALL | re.VERBOSE,
)
_CLOSE = {"(": ")", "[": "]", "{": "}"}


class AttrError(ValueError):
    """An attribute this audit cannot read."""


def _tokens(text: str) -> list[tuple[str, str]]:
    out = []
    for m in _TOKEN.finditer(text):
        for kind in ("str", "ident", "punct"):
            if m.group(kind) is not None:
                out.append((kind, m.group(kind)))
                break
    return out


def _tree(tokens: list[tuple[str, str]]) -> list:
    """Nest delimited groups: a group is `("group", open, children)`."""
    stack: list[tuple[str, list]] = [("", [])]
    for tok in tokens:
        kind, text = tok
        if kind == "punct" and text in _CLOSE:
            stack.append((text, []))
        elif kind == "punct" and text in _CLOSE.values():
            opener, children = stack.pop()
            if not opener or _CLOSE[opener] != text:
                raise AttrError("unbalanced delimiters")
            stack[-1][1].append(("group", opener, children))
        else:
            stack[-1][1].append(tok)
    if len(stack) != 1:
        raise AttrError("unbalanced delimiters")
    return stack[0][1]


def _split_commas(tts: list) -> list[list]:
    parts, cur = [], []
    for tt in tts:
        if tt == ("punct", ","):
            parts.append(cur)
            cur = []
        else:
            cur.append(tt)
    if cur:
        parts.append(cur)
    return parts


def _unquote(lit: str) -> str:
    m = re.fullmatch(r'[bc]?r(#*)"(.*)"\1', lit, re.DOTALL)
    return m.group(2) if m else lit[lit.index('"') + 1 : -1]


@dataclass
class Meta:
    """One attribute: its path, and its `(…)` arguments or `= value`."""

    path: tuple[str, ...]
    args: list | None = None
    value: str | None = None


def _meta(tts: list) -> Meta:
    path, i = [], 0
    while i < len(tts) and tts[i][0] == "ident":
        path.append(tts[i][1].removeprefix("r#"))
        i += 1
        if i < len(tts) and tts[i] == ("punct", "::"):
            i += 1
        else:
            break
    meta = Meta(tuple(path))
    rest = tts[i:]
    if rest and rest[0][0] == "group" and rest[0][1] == "(":
        meta.args = rest[0][2]
    elif len(rest) == 2 and rest[0] == ("punct", "=") and rest[1][0] == "str":
        meta.value = _unquote(rest[1][1])
    return meta


# --- cfg predicates ----------------------------------------------------------

TEST = ("opt", "test", None)


def _predicate(tts: list):
    """Parse a `ConfigurationPredicate` into a tuple tree."""
    if not tts or tts[0][0] != "ident":
        raise AttrError("malformed cfg predicate")
    name = tts[0][1]
    if len(tts) == 1:
        if name in ("true", "false"):
            return ("const", name == "true")
        return ("opt", name, None)
    if len(tts) == 2 and name in ("all", "any", "not") and tts[1][0] == "group":
        args = [_predicate(p) for p in _split_commas(tts[1][2])]
        if name == "not":
            if len(args) != 1:
                raise AttrError("not() takes one predicate")
            return ("not", args[0])
        return (name, tuple(args))
    if len(tts) == 3 and tts[1] == ("punct", "=") and tts[2][0] == "str":
        return ("opt", name, _unquote(tts[2][1]))
    raise AttrError("malformed cfg predicate")


def _options(pred, acc: set) -> set:
    if pred[0] == "opt":
        acc.add(pred)
    elif pred[0] == "not":
        _options(pred[1], acc)
    elif pred[0] in ("all", "any"):
        for p in pred[1]:
            _options(p, acc)
    return acc


def _eval(pred, env: dict) -> bool:
    tag = pred[0]
    if tag == "opt":
        return env[pred]
    if tag == "const":
        return pred[1]
    if tag == "not":
        return not _eval(pred[1], env)
    if tag == "all":
        return all(_eval(p, env) for p in pred[1])
    return any(_eval(p, env) for p in pred[1])


def _assignments(pred):
    others = sorted(_options(pred, set()) - {TEST}, key=repr)
    for values in itertools.product((False, True), repeat=len(others)):
        yield dict(zip(others, values))


def test_only(pred) -> bool:
    """False in every assignment with `test` off, and true in some with `test` on."""
    envs = list(_assignments(pred))
    return not any(_eval(pred, {**env, TEST: False}) for env in envs) and any(
        _eval(pred, {**env, TEST: True}) for env in envs
    )


def enabled_by_test(pred) -> bool:
    """True with `test` on and false with `test` off, for some assignment."""
    return any(
        _eval(pred, {**env, TEST: True}) and not _eval(pred, {**env, TEST: False})
        for env in _assignments(pred)
    )


# --- items -------------------------------------------------------------------

_ATTR_OPEN = re.compile(r"#\s*(!)?\s*\[")
_MOD_DECL = re.compile(
    r"(?<![\w#])(?:pub\s*(?:\([^)]*\))?\s*)?(?:unsafe\s+)?\bmod\s+(?:r#)?(\w+)\s*([;{])"
)


@dataclass
class Item:
    """An item that carries attributes or declares a module, with its attributes."""

    line: int
    depth: int
    inner: bool
    end: int = -1  # offset just past the last attribute
    attrs: list[Meta] = field(default_factory=list)
    mod_name: str | None = None
    out_of_line: bool = False
    error: str | None = None

    def predicate(self):
        clauses = []
        for meta in self.attrs:
            if meta.path == ("cfg",):
                parts = _split_commas(meta.args or [])
                if len(parts) != 1:
                    raise AttrError("cfg takes one predicate")
                clauses.append(_predicate(parts[0]))
        return ("all", tuple(clauses))

    def paths(self) -> list[str]:
        return [m.value for m in self.attrs if m.path == ("path",) and m.value is not None]


def _depths(code: str) -> list[int]:
    depths, d = [], 0
    for ch in code:
        depths.append(d)
        if ch == "{":
            d += 1
        elif ch == "}":
            d = max(d - 1, 0)
    return depths


def parse_items(raw: str) -> list[Item]:
    """Every attribute run and every module declaration of a source file."""
    code = strip_noncode(raw)
    depths = _depths(code)
    items: list[Item] = []
    current: Item | None = None
    for m in _ATTR_OPEN.finditer(code):
        if current is not None and m.start() < current.end:
            continue  # inside an attribute already read
        end = match_close(code, m.end() - 1, "[", "]")
        inner = m.group(1) is not None
        if current is None or inner or current.inner or code[current.end : m.start()].strip():
            current = Item(line_of(code, m.start()), depths[m.start()], inner)
            items.append(current)
        try:
            current.attrs.append(_meta(_tree(_tokens(raw[m.end() : end - 1]))))
        except AttrError as e:
            current.error = str(e)
        current.end = end
    by_end = {item.end: item for item in items if not item.inner}
    for m in _MOD_DECL.finditer(code):
        item = by_end.get(len(code[: m.start()].rstrip()))
        if item is None:
            item = Item(line_of(code, m.start()), depths[m.start()], False)
            items.append(item)
        item.mod_name = m.group(1)
        item.out_of_line = m.group(2) == ";"
    return items


# --- module-file resolution --------------------------------------------------


def module_files(rel: str, name: str, crate_roots: set) -> list[str]:
    """The two locations the module file of `mod NAME;` declared in `rel` can have."""
    parent = posixpath.dirname(rel)
    if rel in crate_roots or posixpath.basename(rel) == "mod.rs":
        base = parent
    else:
        base = posixpath.join(parent, posixpath.splitext(posixpath.basename(rel))[0])
    return [posixpath.join(base, f"{name}.rs"), posixpath.join(base, name, "mod.rs")]


def _on_test_path(rel: str) -> bool:
    return is_test_path(PurePosixPath(rel), PurePosixPath("."))


# --- rules -------------------------------------------------------------------


def find_violations(rel: str, raw: str, tracked: set, crate_roots: set) -> list[str]:
    """Violations in one tracked file, `rel` being its repository path."""
    violations = []
    on_test_path = _on_test_path(rel)
    parent = posixpath.dirname(rel)
    for item in parse_items(raw):
        where = f"{rel}:{item.line}"
        decl = item.mod_name is not None and item.out_of_line
        if decl and item.depth == 0 and item.paths():
            targets = [posixpath.normpath(posixpath.join(parent, p)) for p in item.paths()]
        elif decl and item.depth == 0:
            targets = [f for f in module_files(rel, item.mod_name, crate_roots) if f in tracked]
        else:
            targets = None

        if on_test_path:
            if decl and targets and not all(_on_test_path(t) for t in targets):
                violations.append(
                    f"{where}: `mod {item.mod_name};` in a test path loads {targets}, "
                    "off the test paths (D)"
                )
            continue

        if item.error:
            violations.append(f"{where}: unreadable attribute ({item.error})")
            continue
        try:
            pred = item.predicate()
        except AttrError as e:
            violations.append(f"{where}: unreadable cfg ({e})")
            continue

        for meta in item.attrs:
            if meta.path and meta.path[-1] == "test":
                violations.append(f"{where}: test attribute `{'::'.join(meta.path)}` (A)")

        if not decl:
            if test_only(pred):
                what = "test-only item"
                if item.mod_name:
                    what = f"inline test module `{item.mod_name}`"
                violations.append(f"{where}: {what} off the test paths (B)")
            continue

        if enabled_by_test(pred):
            if item.depth != 0 or item.paths():
                violations.append(
                    f"{where}: test module `{item.mod_name}` cannot be resolved; "
                    "declare it at file level without `#[path]` (C)"
                )
            elif not targets or not all(_on_test_path(t) for t in targets):
                violations.append(
                    f"{where}: test module `{item.mod_name}` must live on a test path, "
                    f"found {targets or 'no tracked file'} (C)"
                )
        elif not item.paths() and targets and any(_on_test_path(t) for t in targets):
            violations.append(
                f"{where}: `mod {item.mod_name};` is not gated on test but loads "
                f"{targets}, on a test path (C)"
            )
    return violations


# --- repository --------------------------------------------------------------


def _run(cmd: list[str]) -> str:
    return subprocess.run(
        cmd, cwd=REPO, stdout=subprocess.PIPE, text=True, check=True
    ).stdout


def crate_roots() -> set[str]:
    meta = json.loads(_run(["cargo", "metadata", "--no-deps", "--format-version", "1"]))
    root = Path(meta["workspace_root"]).resolve()
    return {
        Path(t["src_path"]).resolve().relative_to(root).as_posix()
        for p in meta["packages"]
        for t in p["targets"]
    }


def main() -> int:
    tracked = set(filter(None, _run(["git", "ls-files", "-z", "--", "*.rs"]).split("\0")))
    roots = crate_roots()
    violations = [
        v
        for rel in sorted(tracked)
        for v in find_violations(rel, (REPO / rel).read_text(), tracked, roots)
    ]
    dirs = " and ".join(f"{d}/" for d in sorted(TEST_DIRS))
    files = " and ".join(sorted(TEST_FILES))
    return report(
        f"Test code belongs on the test paths ({dirs} directories, {files} files), "
        "and only test code; unit tests go in an out-of-line `#[cfg(test)] mod tests;`:",
        violations,
    )


if __name__ == "__main__":
    sys.exit(main())
