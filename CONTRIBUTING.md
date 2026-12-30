# Contributing to dynachaos

## Set up a checkout

Install [uv](https://docs.astral.sh/uv/) and a stable Rust toolchain. From the repository root, run

```sh
uv sync --locked --all-extras
uv run --no-sync pytest -q -n auto
```

The sync builds the extension and installs plotting and test dependencies.
After editing Rust, rebuild with `uv run --no-sync maturin develop --release`.

To work without a Rust toolchain, use a clean checkout and run

```sh
uv sync --locked --all-extras --no-install-project
DYNACHAOS_NO_RUST=1 PYTHONPATH=src uv run --no-sync pytest -q -n auto
```

The second command also checks the fallback in an environment with the extension installed.

## Check a change

```sh
uv run --no-sync ruff check src tests scripts benchmarks examples
uv run --no-sync ruff format --check src tests scripts benchmarks examples
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

For browser changes follow the [WebAssembly build and checks](docs/wasm-architecture.md).
The browser crate has its own workspace and lockfile.

Keep changes focused. Include a failing example for a bug and compare numerical
changes against a small reference calculation. Explain tolerances, initial
conditions and any differences between Python and Rust. For figures, include
the affected section and inspect the rendered result at paper size.

Use `safe_load` for figure caches. Direct test output to a temporary directory.
Check `git diff -- figures/ benchmarks/results/` before submitting so a local
run cannot silently replace reference data.

Contributions follow the [Apache License 2.0](LICENSE) and the
[openfluids Code of Conduct](https://github.com/openfluids/.github/blob/main/CODE_OF_CONDUCT.md).
Report vulnerabilities through the [security policy](https://github.com/openfluids/dynachaos/security/policy).
