# Limits of the measurements

## Lorenz channel fit

Type-I intermittency predicts tangency to the diagonal. The Lorenz maxima
in the intermittency figure do not resolve its slope. For
`lorenz_1662_oracle(t_span=(0, 80), dt=0.01)` at the 30th percentile,
an initial perturbation of 1e-12 moved the fitted slope from 0.617 to 1.540.
Extending the run to 1,500 time units still left a spread of 0.48.
Narrowing the channel from the 30th to the 0.5th percentile moved the
slope from 1.223 to 0.819 without convergence. The deterministic logistic
control gave 1.00042829. Treat the Lorenz fit as a check that the channel
was found, and avoid interpreting its numerical value as a tangency estimate.

## Correlation counts

The [scale report](../benchmarks/results/scale_envelope.md) records a
42.95× speedup on 1,000 logistic samples. Two reruns on the same machine
gave 12.03× and 8.86×. Each CI worker reports the median of three timed
calls without a separate warm-up. With three
warm-ups and 15 measured calls, Rust took a median 0.67 ms on eight threads
and 0.88 ms on 24. Record thread count and warm-up when
[comparing backends](rust-acceleration-roadmap.md).

## Browser figures

Platform sine functions can differ in the last bit. In a chaotic region
those differences can grow until individual points separate. The
[browser checks](wasm-architecture.md) distinguish locked orbits, bounded
display approximations and chaotic populations.
