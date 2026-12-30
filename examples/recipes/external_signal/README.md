# Analyze an external signal

From this directory, run

```sh
dynachaos analyze external_signal_recipe.jsonc
```

The recipe reads `external_signal_fixture.npy`. It measures permutation entropy on the samples and uses a two-coordinate delay embedding for correlation dimension and streaming RQA.

In `outputs/external_signal_recipe/`, read `summary.md` first. Check the scaling mask in `results.json` and the reliability warnings in `metadata.json` before reporting a dimension.

To use your own samples, change `input.path` and choose a recurrence threshold in your signal's units. The example uses a Chebyshev distance of 0.18.
