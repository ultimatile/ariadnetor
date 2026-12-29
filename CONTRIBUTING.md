# Contributing to ariadnetor

This document captures the coding conventions you are expected to
follow when adding or modifying code in this repository.

## Building

`cargo make` aliases defined in `Makefile.toml`:

```bash
cargo make build       # Build the whole workspace (debug)
cargo make test        # Run unit + integration + example tests and doctests
cargo make gate        # Local pre-PR gate: fmt-check + clippy + test + doc-check
```

`cargo make gate` is the local pre-PR gate. Its `clippy --all-targets`
step compiles benches; its `test` step runs unit, integration, and
example tests and doctests but does not compile or run benches; its
`doc-check` step builds the workspace docs under default features, private
items included, with rustdoc warnings denied, catching broken or private
intra-doc links and invalid-HTML doc comments that `clippy` and the
doctests do not. Run `cargo make --list-all-steps` for the full task
surface. Plain `cargo test --workspace` does not run example tests;
`cargo make test-examples` runs them alone.

### Ad-hoc QA tools (outside the gate)

These are run on demand, not wired into `gate`:

```bash
cargo make external-types  # layer-leak gate: no lower-layer/foreign type leaks through a public API
cargo make public-api      # print the public API surface per crate (review surface changes)
cargo semver-checks        # semver-compatibility check (once a baseline is published)
cargo make mutants         # mutation testing (shipped pass; faithful run is both below)
cargo make litmus          # pluggability litmus: host-pinned crates against the alternate Host substrate
```

Run `cargo make litmus` when changing the host-pinned surface (the
`Host` alias, `host_order()` constructors, the `host_ops` extension
traits, or any code that runs on `Host::shared()`, such as the algorithms
crate) or before opening a PR that touches it. It rebuilds the crates on
that surface with `Host` aliased to a distinct backend and runs their tests,
confirming the call-site-backend design still holds against a non-native
substrate. The cheaper per-diff regression guards live in the pre-commit
hooks.

Run `cargo make external-types` when changing a gated crate's public
surface. It verifies, per crate, that no type outside the crate's
`allowed-external-types.toml` appears in its public API, so a lower-layer
or foreign type cannot leak through without a declared dependency edge.
The mid-layer crates (`ariadnetor-tensor`, `ariadnetor-linalg`) use EXACT
allow-lists; the `ariadnetor` umbrella uses workspace-facade globs plus
exact non-workspace exceptions. To intentionally widen a surface, add the
new fully-qualified path to that crate's allow-list; a newly flagged
lower-layer or foreign type that was not intended is a leak to fix, not to
whitelist. The check needs a nightly toolchain that emits rustdoc JSON
format 57 (the rustdoc-JSON schema version, bumped by nightly as the
output structure evolves) together with `cargo-check-external-types` 0.5.0 (install with
`cargo install cargo-check-external-types@0.5.0`; the rolling `+nightly`
works, `nightly-2025-10-25` is too old). The version is not pinned in the
repo — it is a `PATH` tool like the other ad-hoc QA commands. If a future
nightly outpaces the tool's supported format, bump the tool or pin a
compatible nightly.

`cargo make mutants` runs the shipped mutation pass with default features,
so arpack is OFF. The ARPACK backend falls outside that pass by
construction — it is never compiled — so it has a companion task and the
faithful run is both:

```bash
cargo make mutants         # shipped pass: default features (arpack off)
cargo make mutants-arpack  # the #[cfg(feature = "arpack")] krylov backend
```

A bare `cargo mutants` keeps its working copies in the system temp
directory, which the OS deletes by age, so a run long enough to cross that
threshold breaks partway through. `cargo make mutants` puts them under
`target/` instead — use it for the shipped pass. A run that finishes cleans
up after itself; a killed one leaves its copies in `target/mutants-scratch`
for you to remove.

Where a file scanner watches the user area (endpoint security, Spotlight),
the copies under `target/` are the slow path: every build product gets
inspected. `cargo make mutants-sharded` runs the same shipped pass with the
copies back in the system temp directory, split into `MUTANTS_SHARDS`
(default 40) shards run one after another, each in a copy of its own, so
that no copy is in use for longer than one shard takes. Keep one shard well
inside the age threshold, and raise `MUTANTS_SHARDS` if a shard still
breaks partway. A shard that reaches a verdict is skipped when the task is
rerun, so an interrupted pass resumes at the shard it stopped in, even
after a kill or a reboot. Rerun once the pass has finished, the task
reports the same merged lists again over the same tree; over a changed tree
it starts a new pass, which replaces them. The merged
`caught.txt` / `missed.txt` / `timeout.txt` / `unviable.txt` land in
`mutants-shards/<n>/` at the repository root, next to the resume state and
out of `cargo clean`'s reach.

The shards of a pass are comparable only if they all see the same tree and
environment, so keep both fixed for the length of the pass; running it in a
worktree of its own is the easy way. The task catches the common slips
between invocations, and only those: it refuses to resume once HEAD, the
uncommitted changes to tracked files or the mutant list differ from what
the pass started from — remove `mutants-shards/<n>` to start over.
Untracked files, edits made while an invocation is running, and changes to
the environment, the toolchain or cargo-mutants go unnoticed. It also refuses
to run while another pass with the same shard count is running (where
`flock` or `lockf` is installed; without either it warns and runs
unlocked), refuses a shard count too large for every shard to hold a mutant
of every package that has mutants, and refuses any argument.

`mutants-arpack` builds with `--features arpack`, compiling the ARPACK
backend that the shipped pass (arpack off by default) never builds — which
is why its mutants trivially pass the shipped run; the pass itself needs
the system ARPACK library at build time. It scopes mutation with `--file`
to the two files that hold that feature-gated region, so it audits what the
shipped run cannot reach rather than re-mutating the rest of the crate, and
uses
`--test-workspace false` to scope testing to the only crate whose tests can
kill the mutants. It writes to its own `target/mutants-arpack` directory so
its results coexist with the shipped pass's; triage its `missed.txt`
independently — there, as in the shipped run, "missed" means untested.

## Releasing

Publishing a version to crates.io is driven by
[`cargo-release`](https://github.com/crate-ci/cargo-release) (install once:
`cargo install cargo-release`), configured in `release.toml` and wrapped by a
`cargo make` task. The release also needs the system ARPACK-NG library, since
its pre-release check builds the `arpack` feature:

```bash
cargo make release 0.0.4              # dry-run: prints the full plan
cargo make release 0.0.4 --execute    # bump + publish + tag (no push)
SKIP=protect-default-branch git push --follow-tags   # push commit + tag
```

Pass the version and flags directly, without a `--` separator: `cargo make`
forwards a `--` into the `cargo release` invocation, where it makes clap read a
following `--execute` as a positional and abort.

One `--execute` run does what would otherwise be an error-prone manual
sequence: it bumps the shared workspace version, rewrites the hard-coded
`version = "…"` requirement on every internal path dependency to match,
checks that every crate's packaged targets build, publishes each crate in
dependency order — waiting for each to appear on the index before the crate
that needs it — and creates one `vX.Y.Z` tag. Because
crates.io versions are immutable, always run the dry-run first and read the
plan. The external `arpack` dependency happens to share the internal crates'
version number; `cargo-release` only rewrites `path` dependencies, so it is left
untouched (a blanket find-and-replace would not be — do not bump versions that
way).

The packaged-target check is `release.toml`'s pre-release hook,
`scripts/check-packaged-targets.sh`. `cargo package` drops a dev-dependency
that has a `path` but no `version`, and its own verification builds only the
library and binaries, so a test, bench, or example that needs such a
dev-dependency would be published unbuildable. The check packages the
workspace, builds every target of each package from the package itself
against the other packages, with default features and with all features, and
aborts the release before anything is committed or published if one fails.
`cargo make package-check` runs it on its own.

`release.toml` sets `push = false`, so the release commit and tag stay local
until the explicit `git push` above; the `SKIP=` bypass is needed because the
pre-push hook guards the default branch.

## Coding Conventions

### Public API surface taxonomy

Every workspace `pub` item placement is anchored to one of three
layers. New additions are placed by the rule, not by analogy with
neighbours.

| Layer | Visibility | Membership rule |
| --- | --- | --- |
| User-API | `pub` in member crate **and** re-exported by umbrella `ariadnetor` | The umbrella surface. Covers inherent methods on `Tensor` / `DenseTensor` / `BlockSparseTensor`, free fns (e.g. `add_all`, `linear_combine`, `contract`, `eig`), trait extensions, error/result types, and traits re-exported as type-parameter shapes. |
| Mid-layer | `pub` in member crate, **not** re-exported by umbrella | Workspace-internal consumer API. Reachable only via a direct member-crate dependency (e.g. `ariadnetor-mps` depending directly on `ariadnetor-tensor`). The `*TensorData` joined-form bundle and storage-half basic accessors live here. |
| Internal | `pub(crate)` | Consumed only by in-crate forwarders. New items default here unless a Mid-layer or User-API caller exists. |

Re-exporting a type does not automatically promote its inherent
methods to User-API. Even when `ariadnetor` re-exports a struct as a
generic type-parameter shape, classify each inherent method
independently: some may stay at Mid-layer or Internal. The
membership rule applies per-item, not per-type.

When adding a new `pub` item, check the rule in this order:

1. Is the umbrella `ariadnetor` going to re-export it? → User-API.
2. Will a sibling workspace crate call it directly (bypassing the
   umbrella)? → Mid-layer.
3. Otherwise → Internal (`pub(crate)`).

If demoting to `pub(crate)` triggers a `dead_code` warning, the item
was already dead under the narrower visibility — remove it rather
than annotate.

A crate's `test_fixtures` module, gated on
`cfg(any(test, feature = "test-fixtures"))`, sits outside the three
layers. It is test support, not library API, and its items are `pub`
even when no sibling crate uses them, because the crate's own
integration tests, benches, and example tests are separate crates
that `pub(crate)` cannot reach.

#### Raw / expert constructors stay below the umbrella

A raw or expert-like constructor — one that takes a raw flat buffer,
an explicit `MemoryOrder`, or an explicit backend, and so requires the
caller to uphold layout / order invariants the safe surface hides —
must never be a `pub` inherent method on an umbrella-re-exported type
(`Tensor` / `DenseTensor` / `BlockSparseTensor`). Re-export makes such
a method unavoidably User-API, where its only legitimate callers are
internal layers. Place it at the Mid-layer instead (`*TensorData`,
`pub` but not re-exported — reached through a direct member-crate
dependency, or through the `ComputeBackendTensorExt` backend-aware
constructors), or Internal (`pub(crate)`). End users construct tensors
through the safe surface (`zeros` / `ones` / `eye` / `from_block_fn` /
`get` / `set`); raw flat-buffer wrapping is a member-crate concern.

### Naming

#### In-place vs out-of-place method pairs

When a method comes in two flavors — one that mutates through
`&mut self` and one that returns a new value from `&self` — name
them as a pair using the **`-ed` suffix** for the out-of-place
variant:

| in-place (`&mut self`)        | out-of-place (`&self`)         |
| ----------------------------- | ------------------------------ |
| `scale(&mut self, factor)`    | `scaled(&self, factor)`        |
| `normalize(&mut self)`        | `normalized(&self)`            |

Rationale:

- `&mut self` already conveys in-place mutation; an `_in_place`
  suffix is redundant.
- `-ed` reads naturally in English as "the X-ed version of self,"
  matching the semantic of "the value after applying X."
- Aligns with the standard library's `sort` (in-place) /
  `sorted` (out-of-place, on iterators) pattern.

### Error types

Error enums derive their `Display` / `Error` / `From` impls with
`thiserror`; do not hand-write them. A variant's `#[error("...")]`
describes its own layer only — expose an inner error through `#[from]` /
`#[source]` (or `#[error(transparent)]` for a pure re-tag), never by
re-rendering it into the wrapper's own message.

#### Exception: `ArpackError` mirrors `arpack::Error`

`ArpackError` (`krylov/arpack.rs`) re-declares the upstream
`arpack::Error` variant-for-variant with a hand-written `From`, instead
of holding it via `#[from]`. This keeps the pre-1.0, FFI-bound `arpack`
type off our public API, at the cost of maintaining the mirror. It is
sound only because `arpack::Error` is a leaf (info codes, no nested
`source()`), so re-materializing its data drops no cause. Do not mirror
an inner error that has its own `source()` chain.

#### Exception: `TwoSiteHeffError` is converted, not wrapped

`TwoSiteHeffError` (`two_site_heff/error.rs`) is crate-internal, so a
public error cannot hold it via `#[from]`. Each algorithm that builds a
2-site effective Hamiltonian converts it with a hand-written `From` into
variants of its own public error. Those variants carry the messages, so
`TwoSiteHeffError` implements neither `Display` nor `Error`. Like
`ArpackError`'s source, it is a leaf, so the conversion drops no cause.

### Test layout

The test paths are `tests/` and `test_fixtures/` directories and files
named `tests.rs` or `test_util.rs`. In any other file, unit tests go out of
line, not in Rust's customary inline `mod tests { … }`: declare
`#[cfg(test)] mod tests;` at the top level of the file, adding any further
condition its tests need, and put the tests in the file that declaration
loads, such as `foo/tests.rs` for `foo.rs`. A search for production uses of
an item can then drop unit tests by path, which it has to, since `rg` knows
nothing of `#[cfg(test)]`:

```bash
rg -g '!**/tests/**' -g '!**/tests.rs' -g '!**/test_util.rs' -g '!**/test_fixtures/**' <pattern> crates/
```

The `audit-test-code-in-test-paths` pre-commit hook checks this layout when
you commit.

## Profiling

The workspace `[profile.bench]` is configured for sampling-profiler
use (`debug = "line-tables-only"`, `split-debuginfo = "packed"`),
producing `.dSYM` (macOS) / `.dwp` (Linux) bundles next to bench
binaries without affecting optimization. `samply record` is
supported on Linux and macOS only.

Recipe (using `samply` and `profiler-cli` `pq`):

```sh
mkdir -p target/samply

cargo bench --bench block_sparse_ops --no-run
# → target/release/deps/block_sparse_ops-<hash>

samply record --save-only -o target/samply/<name>.json.gz -- \
  target/release/deps/block_sparse_ops-<hash> \
  --bench --profile-time=10 '<criterion-id-regex>'

# pq does not resolve symbols from a local .dSYM bundle directly.
# Run samply load as a local symbol-server sidecar and pass the
# token URL to pq:
samply load --no-open target/samply/<name>.json.gz &
# Extract http://127.0.0.1:<port>/<token> from samply output.

pq load target/samply/<name>.json.gz --symbol-server <token-url>
pq thread samples-bottom-up         # self-time ranking
pq thread functions --min-self 1    # hot functions
pq thread samples-bottom-up --json  # for jq pipelines
```

`--profile-time=N` runs the matched benchmark for ~N seconds
without statistical analysis — designed for sampling-profiler
integration.
