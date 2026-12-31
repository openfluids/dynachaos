# Analyse a measured signal

Start with one of the [two runnable recipes](../examples/README.md). Copy its
directory and edit the JSONC configuration. Relative paths resolve from that
file, so the same command works from a different working directory.

## Prepare the samples

Use a one-dimensional, nonempty array of finite real numbers. Save it with
`np.save` or select an array from a NumPy archive with `input.npz_key`.
A single-array archive needs no key. Extract a channel or an observable from
multivariate data before running the CLI.

Check sample spacing and gaps. A delay of `tau` means that many samples.
After resampling, the same delay may represent a different physical time.
Record the interval, units, discarded transient and any filtering or reduction
alongside the configuration.

## Choose a diagnostic

- **Permutation entropy** measures the diversity of orderings of `d` delayed
  samples. The CLI accepts dimensions 2 through 10. Compare the number of
  available windows with the `d!` possible patterns. A short series can
  appear ordered simply because few patterns were observed.
- **Correlation dimension** estimates a slope on a log–log plot of pair
  counts against radius. Inspect `local_slopes` and `scaling_mask`. Check
  stability across embedding dimensions and Theiler windows. The standard
  error describes the chosen fit and cannot establish that a scaling
  region exists. Both counting backends use all eligible pairs.
- **Recurrence quantification** describes returns to nearby states. Specify
  the distance metric, threshold and minimum line lengths when comparing
  records. Use `rqa_streaming` for scalar measures. See the
  [memory estimates](rqa-scaling-design.md) before using `rqa_dense` or an
  automatic percentile.

For repeated trajectories, the [ensemble growth API](ensemble-growth.md)
estimates how quickly their spread changes over a chosen interval.

## Check the result

Run `dynachaos analyze path/to/config.jsonc`. Give each experiment its own
`output.dir`. A successful rerun replaces the three files there.

1. Read `summary.md` for the input and a short preview.
2. Check `metadata.json` for effective data length, backend, parameters,
   sampling notes, warnings and unresolved verdicts. Peak RSS includes the
   process and may reflect an earlier diagnostic.
3. Use `results.json` for full arrays and estimates. A JSON `null` can
   represent an undefined numerical result. Keep it distinct from zero.

Repeat the calculation on a different interval and vary the settings that
define the estimate. Report sensitivity alongside the number.
