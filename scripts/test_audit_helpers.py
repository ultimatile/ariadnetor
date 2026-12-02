#!/usr/bin/env python3
"""Contract tests for the pre-commit source-audit helpers and audits.

Runner-free: plain asserts, non-zero exit on failure. Wired as a pre-commit
hook on the audit scripts so a regression in the (now non-trivial) scanner is
caught locally rather than silently weakening the audits.
"""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import audit_common as ac  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), SCRIPTS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    # registered first: a dataclass resolves its annotations through it
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def test_line_comment_not_eaten_inside_string():
    out = ac.strip_noncode('let u = "a//b"; let x = NativeBackend;\n')
    assert "NativeBackend" in out, "// inside a string must not consume the rest of the line"


def test_braces_in_literals_do_not_unbalance_cfg_test_match():
    src = '#[cfg(test)]\nmod tests { let s = "}"; let c = ' "'{'" "; fn f(){ let _ = NativeBackend; } }\nlet real = NativeBackend;\n"
    out = ac.strip_cfg_test_mods(ac.strip_noncode(src))
    assert out.count("NativeBackend") == 1, "cfg(test) mod with brace literals must be fully stripped"
    assert "let real = NativeBackend" in out, "real code after the test mod must survive"


def test_lifetimes_preserved():
    out = ac.strip_noncode("fn f<'a>(x: &'a str) -> &'a str { x }\n")
    assert "'a" in out, "lifetimes must not be treated as char literals"


def test_nested_block_comment_removed():
    out = ac.strip_noncode("let a=0; /* outer /* inner */ still */ let b=NativeBackend;\n")
    assert "NativeBackend" in out and "still" not in out, "nested block comments must be fully removed"


def test_raw_strings_blanked_whole():
    # Each literal is followed by real code that must survive, and its content
    # must not leak: a raw string reads no escapes, and closes only at `"`
    # followed by as many hashes as it opened with.
    for lit in ('r""', 'r"\\"', 'r#"a " b"#', 'r##"a "# b"##', 'br#"{"#', 'cr"\'"'):
        out = ac.strip_noncode(f"let s = {lit}; let x = NativeBackend;\n")
        assert "NativeBackend" in out, f"code after {lit} must survive"
        assert out.count('"') == 0 and "{" not in out and "'" not in out, (
            f"the content and delimiters of {lit} must be blanked"
        )


def test_escaped_quote_char_literal_blanked_whole():
    for lit in ("'\\''", "'\\\\'", "'\\n'", "'\\u{7b}'"):
        out = ac.strip_noncode(f"let c = {lit}; let x = '{{'; let y = NativeBackend;\n")
        assert "NativeBackend" in out and "{" not in out and "'" not in out, (
            f"{lit} and the literal after it must be blanked whole"
        )


def test_raw_identifier_is_not_a_raw_string():
    out = ac.strip_noncode('mod r#tests { let s = "x"; } let y = NativeBackend;\n')
    assert "r#tests" in out and "NativeBackend" in out, "`r#name` must stay code"


def test_cfg_test_mod_visibility_and_raw_ident():
    for decl in ("pub mod tests", "pub(crate) mod tests", "mod r#tests"):
        src = f"#[cfg(test)]\n{decl} {{ let _ = NativeBackend; }}\nlet real = 1;\n"
        out = ac.strip_cfg_test_mods(ac.strip_noncode(src))
        assert "NativeBackend" not in out, f"cfg(test) `{decl}` must be stripped"


def test_twin_pattern_requires_own_twin():
    twin = _load("audit-host-twin-delegation")
    # Non-dispatch ops require their `*_with_backend` twin; dense and
    # block-sparse twins of the SAME method are both accepted.
    assert twin.twin_pattern("permute").search("permute_with_backend(b, x)")
    assert twin.twin_pattern("permute").search("permute_block_sparse_with_backend(b, x)")
    # The layout-dispatched ops accept ONLY the unified bare name -- their
    # `*_with_backend` forms were removed, so matching them would bless a
    # delegation to a symbol that no longer exists.
    assert twin.twin_pattern("svd").search("svd(b, x, nrow)")
    assert twin.twin_pattern("trunc_svd").search("trunc_svd(b, x, nrow, p)")
    assert twin.twin_pattern("qr").search("qr(b, x, nrow)")
    assert twin.twin_pattern("lq").search("lq(b, x, nrow)")
    assert twin.twin_pattern("contract").search("contract(b, x, n)")
    assert twin.twin_pattern("diagonal_scale").search("diagonal_scale(b, x, w, 0)")
    assert not twin.twin_pattern("svd").search("svd_with_backend(b, x)")
    assert not twin.twin_pattern("svd").search("svd_block_sparse_with_backend(b, x)")
    assert not twin.twin_pattern("qr").search("qr_with_backend(b, x)")
    assert not twin.twin_pattern("lq").search("lq_block_sparse_with_backend(b, x)")
    assert not twin.twin_pattern("contract").search("contract_with_backend(b, x)")
    assert not twin.twin_pattern("diagonal_scale").search("diagonal_scale_with_backend(b, x)")
    assert not twin.twin_pattern("diagonal_scale").search(
        "diagonal_scale_block_sparse_with_backend(b, x)"
    )
    # bare-name allowance is scoped to layout-dispatch ops: a non-dispatch op
    # does NOT accept its bare name, still requiring its `*_with_backend` twin
    assert not twin.twin_pattern("eigh").search("eigh(b, x)")
    # inline kernel dispatch must NOT satisfy the check (the `_` blocks the boundary)
    assert not twin.twin_pattern("svd").search("svd_dense(b, x)")
    # delegation to a DIFFERENT method's twin is rejected
    assert not twin.twin_pattern("svd").search("qr_with_backend(b, x)")
    assert not twin.twin_pattern("svd").search("qr(b, x)")
    # prefix overlap must not leak (eig must not accept eigvals' twin)
    assert not twin.twin_pattern("eig").search("eigvals_with_backend(b, x)")


def test_exclusion_is_relative_not_absolute():
    src_dir = Path("/x/tests/repo/crates/ariadnetor-mps/src")
    prod = src_dir / "foo.rs"  # ancestor dir is named "tests"
    genuine = src_dir / "bar" / "tests" / "mod.rs"
    assert not ac.is_test_path(prod, src_dir), "an ancestor 'tests' dir must not disable the audit"
    assert ac.is_test_path(genuine, src_dir), "a genuine tests/ dir under the root must be excluded"


def test_test_fixtures_exclusion_is_relative_not_absolute():
    src_dir = Path("/x/test_fixtures/repo/crates/ariadnetor-algorithms/src")
    prod = src_dir / "foo.rs"  # ancestor dir is named "test_fixtures"
    fixture = src_dir / "test_fixtures" / "dense_fixtures.rs"
    assert not ac.is_test_path(prod, src_dir), (
        "an ancestor 'test_fixtures' dir must not disable the audit"
    )
    assert ac.is_test_path(fixture, src_dir), "a test_fixtures/ dir under the root must be excluded"


def test_test_path_names():
    root = Path("crates/x/src")
    assert ac.is_test_path(root / "a" / "tests.rs", root)
    assert ac.is_test_path(root / "test_util.rs", root)
    # only the exact names count: a `test_fixtures.rs` file, a `tests_*` file
    # and a `test_util/` directory are not test paths
    assert not ac.is_test_path(root / "test_fixtures.rs", root)
    assert not ac.is_test_path(root / "a" / "tests_helper.rs", root)
    assert not ac.is_test_path(root / "test_util" / "mod.rs", root)


_HOOK = []


def _violations(rel, src, tracked=(), roots=()):
    """What the test-code-in-test-paths audit reports in `src`."""
    if not _HOOK:
        _HOOK.append(_load("audit-test-code-in-test-paths"))
    return _HOOK[0].find_violations(rel, src, set(tracked), set(roots))


def _flags(*args, **kwargs):
    return bool(_violations(*args, **kwargs))


def _expect(flagged, *srcs):
    """Each source, as `a/b.rs`, is flagged exactly when `flagged` is true."""
    for src in srcs:
        assert _flags("a/b.rs", src) == flagged, f"{'must' if flagged else 'must not'} flag {src!r}"


def test_test_attributes_flagged():
    # rule A: an attribute whose path ends in `test`
    _expect(True, "#[test]\nfn t() {}\n", "#[tokio::test]\nasync fn t() {}\n")
    _expect(False, '#[cfg_attr(feature = "x", derive(Debug))]\nstruct S;\n')


def test_test_only_items_flagged():
    # rule B: an item compiled only under test, other than an out-of-line module
    _expect(
        True,
        "#[cfg(test)]\nmod tests {}\n",
        '#[cfg(all(test, feature = "x"))]\nmod t {}\n',
        "#[cfg(not(not(test)))]\nmod t {}\n",
        "#[cfg(unix)]\n#[cfg(test)]\nfn f() {}\n",
        "#[cfg(test)]\nfn helper() {}\n",
        "#![cfg(test)]\nfn f() {}\n",
    )


def test_items_that_are_not_test_only_pass():
    _expect(
        False,
        '#[cfg(feature = "test-fixtures")]\nmod t {}\n',
        "#[cfg(not(test))]\nmod t {}\n",
        "#[cfg(any(test, unix))]\nfn f() {}\n",
        "#[cfg(false)]\nfn disabled() {}\n",
    )


def test_test_code_in_comments_and_literals_ignored():
    _expect(
        False,
        "// #[test]\nfn f() {}\n",
        "/// ```\n/// #[cfg(test)] mod t {}\n/// ```\nfn f() {}\n",
        'const S: &str = "#[test]";\n',
        'const S: &str = r#"#[cfg(test)] mod t { " }"#;\n',
    )
    assert _flags("a/b.rs", 'const S: &str = r"\\";\n#[test]\nfn t() {}\n'), (
        "a test after a raw string ending in a backslash must be seen"
    )


def test_test_module_resolution():
    # rule C, test-enabled declarations: the module file must be tracked and
    # on a test path, by the Rust module-path rule
    decl = "#[cfg(test)]\nmod tests;\n"
    assert not _flags("a/b.rs", decl, tracked={"a/b/tests.rs"})
    assert not _flags("a/b/mod.rs", decl, tracked={"a/b/tests.rs"}), "a mod.rs is its dir's module"
    restricted = "#[cfg(test)]\npub(super) mod tests;\n"
    assert not _flags("a/b.rs", restricted, tracked={"a/b/tests.rs"}), "pub(super) is a declaration"
    assert _flags("a/b.rs", restricted), "a pub(super) declaration is resolved too"
    assert _flags("a/b.rs", decl, tracked={"a/tests/mod.rs"}), "the parent's tests are not b's"
    assert not _flags("benches/x.rs", decl, tracked={"benches/tests.rs"}, roots={"benches/x.rs"})
    assert not _flags("a/b.rs", 'const S: &str = "{";\n' + decl, tracked={"a/b/tests.rs"}), (
        "a brace in a literal must not make the declaration look nested"
    )
    assert _flags("a/b.rs", "#[cfg(test)]\nmod helpers;\n", tracked={"a/b/helpers.rs"})
    assert _flags("a/b.rs", decl), "a declared file that is not tracked"
    for src in (
        '#[cfg(test)]\n#[path = "x.rs"]\nmod tests;\n',
        "mod a {\n    #[cfg(test)]\n    mod tests;\n}\n",
    ):
        found = _violations("a/b.rs", src, {"a/b/tests.rs", "a/b/a/tests.rs"})
        assert any("cannot be resolved" in v for v in found), f"unresolvable: {src!r}"
    fixtures = '#[cfg(any(test, feature = "test-fixtures"))]\npub mod test_fixtures;\n'
    roots = {"a/lib.rs"}
    assert not _flags("a/lib.rs", fixtures, tracked={"a/test_fixtures/mod.rs"}, roots=roots)
    assert _flags("a/lib.rs", fixtures, tracked={"a/test_fixtures.rs"}, roots=roots)


def test_production_module_on_a_test_path_flagged():
    # rule C, declarations not enabled by test
    roots = {"a/src/lib.rs"}
    assert _flags("a/src/lib.rs", "mod test_fixtures;\n", {"a/src/test_fixtures/mod.rs"}, roots)
    assert not _flags("a/benches/x.rs", '#[path = "../tests/f/mod.rs"]\nmod f;\n'), (
        "a bench may load a shared fixture from tests/"
    )


def test_test_path_children_stay_on_test_paths():
    # rule D, and test paths skip rules A-C
    assert _flags("a/src/test_util.rs", "mod support;\n", {"a/src/test_util/support.rs"})
    assert not _flags(
        "a/tests/mps.rs",
        '#[path = "mps/helpers.rs"]\nmod helpers;\n',
        {"a/tests/mps/helpers.rs"},
        {"a/tests/mps.rs"},
    )
    assert _flags("a/tests/x.rs", '#[path = "../prod.rs"]\nmod p;\n'), "a path override off them"
    assert not _flags("a/b/tests.rs", "#[test]\nfn t() {}\n#[cfg(test)]\nmod inner {}\n")


def test_unreadable_attributes_flagged():
    # off the test paths, an attribute the audit cannot read is reported, not
    # silently passed
    _expect(
        True,
        "#[cfg(test]\nfn f() {}\n",
        "#[cfg(a])]\nfn f() {}\n",
        "#[cfg(test, unix)]\nfn f() {}\n",
        "#[cfg(not(a, b))]\nfn f() {}\n",
        "#[cfg(feature = 1)]\nfn f() {}\n",
        '#[cfg("x")]\nfn f() {}\n',
    )


def test_match_close_requires_its_opener():
    assert ac.match_close("a{b}c", 1) == 4
    assert ac.match_close("[[x]", 0, "[", "]") == 4, "an unclosed opener runs to the end"
    try:
        ac.match_close("a{b}", 0)
    except ValueError:
        pass
    else:
        raise AssertionError("a start offset without the opener must be refused")


def test_report_status_and_footer():
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert ac.report("head", [], "foot") == 0
    assert out.getvalue() == "", "no violations prints nothing"
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert ac.report("head", ["v"], "foot") == 1
    assert out.getvalue() == "head\n  v\nfoot\n"


def test_exit_status_over_a_tree():
    # a violation exits 1 and is printed; a clean tree exits 0. The crate root
    # `a/lib.rs` from the metadata loads its tests from `a/tests.rs`, so the
    # clean case also needs the metadata's `src_path` mapped to `a/lib.rs`.
    _flags("a/b.rs", "")
    hook = _HOOK[0]
    real_run, real_repo = hook._run, hook.REPO
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a").mkdir()
        (root / "a" / "b.rs").write_text("fn f() {}\n\n#[cfg(test)]\nmod tests {}\n")
        (root / "a" / "lib.rs").write_text("#[cfg(test)]\nmod tests;\n")
        (root / "a" / "tests.rs").write_text("#[test]\nfn t() {}\n")
        target = {"src_path": str(root / "a" / "lib.rs")}
        metadata = json.dumps({"workspace_root": tmp, "packages": [{"targets": [target]}]})
        try:
            hook.REPO = root
            clean = "a/lib.rs\0a/tests.rs\0"
            for listed, expected in (("a/b.rs\0" + clean, 1), (clean, 0)):
                hook._run = lambda cmd, out=listed: out if cmd[0] == "git" else metadata
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    status = hook.main()
                assert status == expected, f"{listed!r} must exit {expected}, got {status}"
                assert ("a/b.rs:3:" in out.getvalue()) == (expected == 1)
        finally:
            hook._run, hook.REPO = real_run, real_repo


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            failures += 1
            print(f"FAIL {t.__name__}: {e}")
    if failures:
        print(f"{failures}/{len(tests)} audit-helper contract tests failed")
        return 1
    print(f"{len(tests)} audit-helper contract tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
