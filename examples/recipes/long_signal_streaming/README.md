# Analyze a reduced observable

From this directory, run

```sh
dynachaos analyze long_signal_streaming_recipe.jsonc
```

The 160 samples in `downsampled_observable_fixture.npy` give 159 delay vectors. The recipe computes permutation entropy and streaming RQA. Look in `outputs/long_signal_streaming_recipe/` for `summary.md`, `results.json` and `metadata.json`.

The fixture uses the seventh percentile of positive distances. On a long signal, replace `percentile` with an explicit `eps` chosen for your observable. Percentile selection stores pair distances and can exhaust memory even in streaming mode. Record how you downsampled and check whether a finer sampling interval changes the result.
