# Supplementary record timings

From the repository root, run `make init` and `make record-timings`. The latter
validates the [notebook logs](evidence/) and prints seconds per model and pair.
It takes the median of three calls per input table, then sums both sides of
each pair. No GPU or Kaggle access is required for this step.

## Regenerate and compare vectors

The [timing notebook](../../scripts/encoding/source/record-timings.ipynb)
defines the catalog and checkpoint paths for all ten decoders.
The [recorded run](https://www.kaggle.com/code/michaildarm/zeroerpp-record-timings-rtx)
used version 3 on an RTX PRO 6000. Each call includes tokenisation, inference,
normalisation and transfer to the CPU. Loading, warm-up, validation and
saving are excluded. The final repetition supplies the comparison vectors.

Place the notebook's `evidence/` and `embeddings/` under
`downloads/record-timings/`. With access to the private run, download them
directly using the Kaggle CLI.

```bash
kaggle kernels output michaildarm/zeroerpp-record-timings-rtx/3 -p downloads/record-timings --page-size 100
```

Check that `run-status.json` reports no failures. This command checks or
downloads the 100 published record arrays (11.71 GB) and compares both sets.

```bash
make run_module module="python -m utils.record_timings --run-dir downloads/record-timings --data-dir data/benchmarks --download-original --output-dir results/record-timings"
```

See `results/record-timings/summary.json` for hashes and execution details.
`tables.csv` reports cosine drift. `neighbors.csv` checks ordered lists and
neighbour overlap in both directions at depths 1, 5, 10 and 100. The
supplementary timings leave the historical reference tables unchanged.

## Reference comparison

For version 3, all 300 calls completed. None of the 100 output files matched
the original SHA-256 digest. The mean cosine distance across 794,150 vectors
was 0.000138. The largest distance was 0.556607 for Nemotron-8B on the
Scholar side of DBLP–Scholar, at zero-based row 54,267.

Across all queries, the nearest neighbour agreed in 95.29% of cases.
The top-ten sets shared 97.14% of their entries. Compute the latter by
summing `common_neighbors` for `k=10` and dividing by ten times the sum
of `queries` at that depth. Use the original release vectors for all
historical matching results.
