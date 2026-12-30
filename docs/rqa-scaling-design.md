# Memory and runtime of recurrence quantification

Let N be the number of vectors after embedding and d their dimension.
A scalar series of length L supplies N = L − (d − 1)τ vectors.

## Choose the calculation

- `recurrence_matrix` returns the plot and the threshold. Its float64
  distance matrix alone costs 8N² bytes. At N = 20,000 that is 3.2 GB.
  Condensed distances, temporary arrays and the Boolean plot add to the peak.
- `rqa_from_trajectory(X, eps=...)` scans one diagonal or column at a
  time. Scalar measures use histograms of run lengths. The working arrays
  and histograms take O(Nd + N) space and the scan takes O(N²d) time.
- `rqa_streaming_from_trajectory(..., return_counts=True)` also returns
  individual diagonal and vertical lengths. There can be O(N²) of them.
- Omitting `eps` selects a percentile of positive pair distances, or zero
  if there are none. This can use O(N²) space even in streaming mode.
  For a long series, choose a fixed threshold in the metric's units.

The CLI checks the distance matrix estimate for `rqa_dense` against
`scale_limits.dense_rqa_max_bytes` (default 4 GiB). An explicit
`allow_dense_rqa_beyond_envelope` bypasses this check. The limit does
not bound process memory. The [benchmark](../benchmarks/results/scale_envelope.md)
uses a separate multiplier for temporary arrays.

## Counting conventions

Distances equal to the threshold count as recurrences. With the default
Theiler window, RR includes the main diagonal. DET uses the strict upper
triangle and vertical runs use all columns. A positive Theiler window in
`rqa_streaming_from_trajectory` excludes pairs with |i − j| ≤ theiler,
breaking runs at the excluded points. RR still divides by N².

## Example memory measurement

Peak bytes traced with Python 3.12 `tracemalloc` around a warmed
`rqa_streaming_from_trajectory` call on `np.tile([0., 0., 1., 1.], N // 4)`,
with Rust enabled, Euclidean distance, eps = 0.1 and both minima set to 2.

| N | Scalar results | With individual lengths |
|---:|---:|---:|
| 256 | 14,432 | 281,956 |
| 512 | 29,976 | 1,127,676 |
| 1,024 | 60,800 | 4,251,588 |

These measurements cover traced allocations during the call. They exclude
the input and may miss native allocations. Use process RSS for capacity planning.
