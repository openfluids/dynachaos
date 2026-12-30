# Measuring Rust and Python performance

Run the following commands in a [development checkout](../CONTRIBUTING.md).
The benchmark configurations write reports under `benchmarks/results/`.
Use a disposable copy to preserve the published measurements.

```sh
uv run --no-sync python benchmarks/rust_hotspot_profile.py benchmarks/rust_hotspot_profile.jsonc
uv run --no-sync python benchmarks/scale_envelope.py benchmarks/scale_envelope.jsonc
```

The [kernel profile](../benchmarks/results/rust_hotspot_profile.md) reports
median wall time across three runs and peak RSS in fresh processes. Some
backend rows use different input sizes. Compare only matching workloads.

The [scale report](../benchmarks/results/scale_envelope.md) compares pair
counts on identical signals and radius grids and estimates dense recurrence
memory. Its small CI runs check agreement. For timing, fix the thread count
with `RAYON_NUM_THREADS`, warm each backend and report the median, sample
size and machine details. See the [measurement limits](claims-checklist.md).
