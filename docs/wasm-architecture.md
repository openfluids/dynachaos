# Browser calculations

The paper serves precomputed figures. Six figures also let readers change
parameters and recompute the visible data locally. Use the published PNG
and its cached arrays for the paper's reference result.

## Kernel interface

The Python extension in `rust/py` and WebAssembly bindings in `rust/wasm`
call the numerical routines in `rust/core`. Native builds enable Rayon.
The browser crate uses the sequential core and has its own workspace and
lockfile. Each worker owns a WebAssembly instance.

The bindings document parameter ranges, work limits and the layout of
each flat result buffer. Read the returned dimensions before indexing
the data. The kernel can clamp requested dimensions and iteration counts.
For example, `zero_one_k` uses at most 20,000 samples and 100 frequencies,
clamps the cutoff to [2, N] and returns an empty array for fewer than three
samples.

## Rendering and interaction

The [live modules](../site-src/live/) are copied into the site by
`scripts/build_paper.py`. The worker pool schedules a coarse view first,
then finer tiles, on up to eight workers. The tile worker reads the header
and transfers the result buffer. A change of view increments the generation.
Results carry a tile identifier and generation so a late reply cannot
overwrite a newer tile with the same identifier.

The Arnold tongues readout evaluates the cursor position with the point
kernel. It can use a raster lookup while the kernel loads. The point kernel
disables the display shortcut that lets a tile stop within a colour bin.

Hidden tabs pause new work. A narrow screen below 480 CSS pixels requires
an explicit interaction to start a shared live view. With reduced data
enabled the reader keeps the PNG or JSON chart, without a worker pool
or WebAssembly download. Append `?debug=1` for local timing and queue
information.

## Numerical checks

Run the scripts in `scripts/` against the built module. Each comparison
uses the parameter values and initial state for that figure.

| Figure | Check | Agreement |
|---|---|---|
| Arnold tongues | `check_wasm_parity.py` | Native tile, separated by stopping condition and dynamical regime |
| Devil's staircase | `check_wasm_staircase.py` | Cached rotation numbers at D = 0.25 |
| Delayed logistic attractors | `check_wasm_delayed_logistic.py` | Exact orbit samples |
| Torus doubling | `check_wasm_torus_doubling.py` | Exact samples for maps I and IV |
| Double staircase | `check_wasm_modulated_circle.py` | θ rotation within 1e-6, φ rotation within 1e-12 of C |
| Space-time diagrams | `check_wasm_cml_spacetime.py` | Exact for A and C. Model B uses a NumPy ensemble with one-unit-in-the-last-place sine perturbations. |

The circle map changes regime at K = 1/(2π). For exhausted iterations below
that line, the native and browser builds must agree within 1e-14. Above
it, small differences in sine evaluation can separate chaotic orbits.
The test counts differences above 1e-12 and allows at most 5% of that
population to diverge. Locked orbits and early display stops have separate
checks. The script also perturbs the result to check that its limits detect
an error.

## Build and test

From a [development checkout](../CONTRIBUTING.md) with Node and Rust installed, run

```sh
rustup target add wasm32-unknown-unknown
uv run --no-sync python scripts/export_figure_data.py
uv run --no-sync python scripts/build_gallery.py
uv run --no-sync python scripts/build_paper.py
uv run --no-sync python scripts/build_wasm.py
uv run --no-sync python scripts/build_wasm_pkg.py
uv run --no-sync python scripts/check_wasm_paths.py site/wasm pkg
uv run --no-sync python scripts/check_wasm_parity.py
uv run --no-sync python scripts/check_wasm_diagnostics.py
node --test tests/js/*.js
node tests/e2e/live_figure.mjs site
```

The final command needs Chrome. It checks painted values, interaction,
fallbacks and rendering cost. The WebKit smoke test in
`tests/e2e/webkit_smoke.mjs` exercises all six figures at phone and desktop
widths with Playwright. See [vendoring the module](wasm-vendoring.md)
for the files and integrity checks used by other sites.
