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
`cfg` attributes, with `cfg_attr` expanded recursively: a `cfg(Q)` it yields
under condition `C` contributes "`C` implies `Q`". The predicate is
*test-only* when it is false in every assignment with `test` off, and
*enabled by test* when some assignment makes it true with `test` on and
false with `test` off; both are read off its truth table. So
`cfg(all(test, feature = "x"))` is test-only, `cfg(any(test, feature = "x"))`
is enabled by test without being test-only, and `cfg(not(test))` is neither.

Outside the test paths:

- **A**: an attribute whose path ends in `test` (`#[test]`, `#[x::test]`,
  `#[cfg_attr(unix, test)]`), or an attribute other than `cfg` applied under
  a condition enabled by test (`#[cfg_attr(test, derive(Debug))]`), is
  rejected.
- **B**: a test-only item is rejected, unless it is an out-of-line
  `mod NAME;` that rule C accepts.
- **C**: an out-of-line `mod NAME;` enabled by test must be declared at file
  level without a `path` attribute and resolve to a tracked file on a test
  path; one not enabled by test must not resolve to a test path. Path
  overrides of the latter are followed only under a `src/` directory, so a
  bench may still load a shared fixture from `tests/`.

On the test paths:

- **D**: an out-of-line `mod NAME;` declared at file level must not resolve
  to a tracked file off the test paths.

A module file is resolved by the Rust module-path rule: `B/NAME.rs` or
`B/NAME/mod.rs`, where `B` is the declaring file's directory for a crate root
(from `cargo metadata`) or a `mod.rs`, and that directory plus the file's
stem otherwise. A file some declaration loads through `#[path]` resolves its
children beside itself in that load context, so its children are checked
under both bases.

Doctests are out of scope, as is test substrate gated by a feature alone.
Exit status: 0 clean, 1 on a violation, 2 when `git` or `cargo metadata`
fails.
"""

import itertools
import json
import posixpath
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from audit_common import REPO, is_test_path, line_of, report, strip_noncode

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
    """False in every assignment with `test` off."""
    return not any(_eval(pred, {**env, TEST: False}) for env in _assignments(pred))


def enabled_by_test(pred) -> bool:
    """True with `test` on and false with `test` off, for some assignment."""
    return any(
        _eval(pred, {**env, TEST: True}) and not _eval(pred, {**env, TEST: False})
        for env in _assignments(pred)
    )


def _all(preds: list):
    return ("all", tuple(preds))


def _expand(meta: Meta, conds: tuple, out: list) -> None:
    """Flatten `cfg_attr` into `(condition predicates, attribute)` pairs."""
    if meta.path == ("cfg_attr",):
        parts = _split_commas(meta.args or [])
        if not parts:
            raise AttrError("empty cfg_attr")
        cond = _predicate(parts[0])
        for part in parts[1:]:
            _expand(_meta(part), conds + (cond,), out)
    else:
        out.append((conds, meta))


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
    attrs: list = field(default_factory=list)  # expanded (conds, Meta) pairs
    mod_name: str | None = None
    out_of_line: bool = False
    error: str | None = None

    def predicate(self):
        clauses = []
        for conds, meta in self.attrs:
            if meta.path == ("cfg",):
                parts = _split_commas(meta.args or [])
                if len(parts) != 1:
                    raise AttrError("cfg takes one predicate")
                q = _predicate(parts[0])
                clauses.append(("any", (("not", _all(list(conds))), q)) if conds else q)
        return _all(clauses)

    def paths(self) -> list[str]:
        return [m.value for _, m in self.attrs if m.path == ("path",) and m.value is not None]


def _depths(code: str) -> list[int]:
    depths, d = [], 0
    for ch in code:
        depths.append(d)
        if ch == "{":
            d += 1
        elif ch == "}":
            d = max(d - 1, 0)
    return depths


def _attr_end(code: str, bracket: int) -> int:
    depth = 0
    for k in range(bracket, len(code)):
        if code[k] == "[":
            depth += 1
        elif code[k] == "]":
            depth -= 1
            if depth == 0:
                return k + 1
    return len(code)


def parse_items(raw: str) -> tuple[str, list[Item]]:
    """Every attribute run and every module declaration of a source file."""
    code = strip_noncode(raw)
    depths = _depths(code)
    items: list[Item] = []
    current: Item | None = None
    for m in _ATTR_OPEN.finditer(code):
        if current is not None and m.start() < current.end:
            continue  # inside an attribute already read
        end = _attr_end(code, m.end() - 1)
        inner = m.group(1) is not None
        if current is None or inner or current.inner or code[current.end : m.start()].strip():
            current = Item(line_of(code, m.start()), depths[m.start()], inner)
            items.append(current)
        try:
            _expand(_meta(_tree(_tokens(raw[m.end() : end - 1]))), (), current.attrs)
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
    return code, items


# --- module-file resolution --------------------------------------------------


def _bases(rel: str, crate_roots: set, path_loaded: set) -> list[str]:
    parent = posixpath.dirname(rel)
    stem = posixpath.join(parent, posixpath.splitext(posixpath.basename(rel))[0])
    if rel in crate_roots or posixpath.basename(rel) == "mod.rs":
        return [parent]
    if rel in path_loaded:
        return [parent, stem]
    return [stem]


def module_files(rel: str, name: str, crate_roots: set, path_loaded: set) -> list[str]:
    """Every location the module file of `mod NAME;` declared in `rel` can have."""
    return [
        posixpath.join(base, cand)
        for base in _bases(rel, crate_roots, path_loaded)
        for cand in (f"{name}.rs", f"{name}/mod.rs")
    ]


def path_targets(rel: str, raw: str) -> set[str]:
    """Files that file-level declarations in `rel` load through `#[path]`."""
    parent = posixpath.dirname(rel)
    return {
        posixpath.normpath(posixpath.join(parent, p))
        for item in parse_items(raw)[1]
        if item.mod_name and item.out_of_line and item.depth == 0
        for p in item.paths()
    }


def _on_test_path(rel: str) -> bool:
    return is_test_path(PurePosixPath(rel), PurePosixPath("."))


# --- rules -------------------------------------------------------------------


def find_violations(
    rel: str, raw: str, tracked: set, crate_roots: set, path_loaded: set
) -> list[str]:
    """Violations in one tracked file, `rel` being its repository path."""
    violations = []
    on_test_path = _on_test_path(rel)
    parent = posixpath.dirname(rel)
    for item in parse_items(raw)[1]:
        where = f"{rel}:{item.line}"
        decl = item.mod_name is not None and item.out_of_line
        if decl and item.depth == 0 and item.paths():
            targets = [posixpath.normpath(posixpath.join(parent, p)) for p in item.paths()]
        elif decl and item.depth == 0:
            targets = [
                f for f in module_files(rel, item.mod_name, crate_roots, path_loaded)
                if f in tracked
            ]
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

        for conds, meta in item.attrs:
            if meta.path and meta.path[-1] == "test":
                violations.append(f"{where}: test attribute `{'::'.join(meta.path)}` (A)")
            elif meta.path != ("cfg",) and conds and enabled_by_test(_all(list(conds))):
                violations.append(
                    f"{where}: `{'::'.join(meta.path)}` applied only under test (A)"
                )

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
                    "declare it at file level without `path` (C)"
                )
            elif not targets or not all(_on_test_path(t) for t in targets):
                violations.append(
                    f"{where}: test module `{item.mod_name}` must live on a test path, "
                    f"found {targets or 'no tracked file'} (C)"
                )
        elif targets and any(_on_test_path(t) for t in targets):
            if item.paths() and not ("src" in PurePosixPath(rel).parts):
                continue
            violations.append(
                f"{where}: `mod {item.mod_name};` is not gated on test but loads "
                f"{targets}, on a test path (C)"
            )
    return violations


# --- repository --------------------------------------------------------------


def _run(cmd: list[str]) -> str:
    try:
        done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=False)
    except OSError as e:
        raise RuntimeError(f"{' '.join(cmd)}: {e}") from e
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{done.stderr.strip()}")
    return done.stdout


def crate_roots() -> set[str]:
    out = _run(["cargo", "metadata", "--no-deps", "--format-version", "1"])
    try:
        meta = json.loads(out)
        root = Path(meta["workspace_root"]).resolve()
        return {
            Path(t["src_path"]).resolve().relative_to(root).as_posix()
            for p in meta["packages"]
            for t in p["targets"]
        }
    except (ValueError, KeyError, TypeError) as e:
        raise RuntimeError(f"cargo metadata: unexpected output ({e})") from e


def main() -> int:
    try:
        tracked = set(filter(None, _run(["git", "ls-files", "-z", "--", "*.rs"]).split("\0")))
        roots = crate_roots()
    except RuntimeError as e:
        print(f"audit-test-code-in-test-paths: {e}", file=sys.stderr)
        return 2
    sources = {}
    for rel in sorted(tracked):
        try:
            sources[rel] = (REPO / rel).read_text()
        except FileNotFoundError:
            continue  # deleted in the working tree
    path_loaded = set().union(*(path_targets(rel, raw) for rel, raw in sources.items()))
    violations = [
        v
        for rel, raw in sources.items()
        for v in find_violations(rel, raw, tracked, roots, path_loaded)
    ]
    return report(
        "Test code must live on the test paths (tests/ and test_fixtures/ directories, "
        "tests.rs and test_util.rs files); move it to an out-of-line "
        "`#[cfg(test)] mod tests;`:",
        violations,
    )


if __name__ == "__main__":
    sys.exit(main())
