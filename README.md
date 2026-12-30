![dynachaos banner](https://raw.githubusercontent.com/openfluids/dynachaos/main/assets/readme-banner-v3.jpg)

[![CI](https://github.com/openfluids/dynachaos/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/openfluids/dynachaos/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/dynachaos.svg)](https://pypi.org/project/dynachaos/)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fopenfluids%2Fdynachaos%2Fmain%2Fpyproject.toml&label=python)](https://pypi.org/project/dynachaos/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

`dynachaos` analyses time signals from experiments and simulations. Use it
to estimate Lyapunov exponents, measure recurrence and entropy, or follow
a dynamical system through a transition to chaos.

## Install

Use Python 3.12, 3.13 or 3.14.

```sh
python -m pip install dynachaos
```

For plots, install `python -m pip install "dynachaos[viz]"`. The wheels include
the Rust extension. Building from source requires a Rust toolchain.

## Measure a repeating signal

A sensor alternates between two readings. How often does it return to the
same state? The recurrence rate counts the fraction of sample pairs within
a chosen distance of one another.

```python
import numpy as np
from dynachaos.diagnostics.recurrence import rqa_from_trajectory

signal = np.tile([0.0, 1.0], 50)
stats = rqa_from_trajectory(signal, eps=0.1)
print(f"Recurrence rate: {stats['RR']:.1%}")
```

Expected output is `Recurrence rate: 50.0%`. Each reading matches the 50
samples at its own level, including itself. Increase the threshold to 1.0
and every pair matches. This sensitivity is why a recurrence rate needs
a stated threshold and units.

## Analyse your data

Start with a finite one-dimensional NumPy array. The
[analysis guide](https://github.com/openfluids/dynachaos/blob/main/docs/real-analysis-guide.md)
explains how to choose a diagnostic and interpret its warnings. For repeated
analyses, the CLI reads a JSONC file that specifies the input, parameters
and output directory.

From a [source checkout](https://github.com/openfluids/dynachaos), run
either example with the installed command.

```sh
dynachaos analyze examples/recipes/external_signal/external_signal_recipe.jsonc
dynachaos analyze examples/recipes/long_signal_streaming/long_signal_streaming_recipe.jsonc
```

The [first recipe](https://github.com/openfluids/dynachaos/tree/main/examples/recipes/external_signal)
measures permutation entropy, correlation dimension and recurrence.
The [second](https://github.com/openfluids/dynachaos/tree/main/examples/recipes/long_signal_streaming)
uses a downsampled observable. Each writes `results.json`, `metadata.json`
and `summary.md` relative to its configuration file. Check the reliability
warnings before quoting an estimate.

For long signals, choose an explicit recurrence threshold. Automatic
percentiles require pairwise distances. Even with a fixed threshold,
the scan can take quadratic time. See the
[memory limits](https://github.com/openfluids/dynachaos/blob/main/docs/rqa-scaling-design.md)
before choosing a sample size.

For an ensemble of trajectories, the Python API can also estimate
[finite-time growth of the spread](https://github.com/openfluids/dynachaos/blob/main/docs/ensemble-growth.md).
The fit describes the chosen observation window. A positive slope alone
does not establish chaos.

## Explore the reproductions

The [interactive paper](https://openfluids.github.io/dynachaos/) follows
Kunihiko Kaneko's work on circle maps, torus doubling, intermittency and
coupled map lattices. The [figure gallery](https://openfluids.github.io/dynachaos/gallery.html)
links to full-resolution plots. Each paper figure includes the code for
a small reproduction. Six let you change parameters in the browser.

## How we check the results

Tests compare small systems against known answers, including finite
differences for the coupled lattice Jacobian. They also compare Rust
kernels with Python implementations and check the browser calculations
against reference data. In chaotic regions, small rounding differences
can separate two trajectories. The
[browser checks](https://github.com/openfluids/dynachaos/blob/main/docs/wasm-architecture.md)
describe which quantities can be compared there.

The repository includes the numerical arrays behind the plots. To check
the caches from a checkout without running the simulations, use
`dynachaos verify caches all`. To check the rendered PNGs as well, install
`dynachaos[viz]` and run `dynachaos verify outputs all`.

## Contributing and citation

See [CONTRIBUTING.md](https://github.com/openfluids/dynachaos/blob/main/CONTRIBUTING.md)
for setup and tests, and the [changelog](https://github.com/openfluids/dynachaos/blob/main/CHANGELOG.md)
for release notes. Cite the software using
[CITATION.cff](https://github.com/openfluids/dynachaos/blob/main/CITATION.cff).

Created by Ricardo Frantz. Distributed under the
[Apache License 2.0](https://github.com/openfluids/dynachaos/blob/main/LICENSE).
See [NOTICE](https://github.com/openfluids/dynachaos/blob/main/NOTICE) for attribution.
