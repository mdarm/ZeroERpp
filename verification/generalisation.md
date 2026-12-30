# Reproduce the generalisation experiments

Run from the repository root with Docker and Make. The CPU replay uses the
[Zenodo dataset](https://doi.org/10.5281/zenodo.25582807) and downloads
the tables and embeddings without credentials.

```bash
make init
make generalisation
```

Allow about 70 GB free. The [downloader](../data/generalisation_release.py)
checks five NumPy archives, five encoder logs and the manifest (8.50 GB)
under `downloads/generalisation-v1/`. It restores 258 float32 arrays and
the logs (31.89 GB) under `data/generalisation-inputs/vectors/` and verifies
their SHA-256 checksums against the [repository manifest](../data/generalisation-manifest.json).
The replay prepares the 15 source CSVs from `generalisation-tables.zip`
under `data/generalisation-inputs/tables/` and checks or downloads 217
original inputs (21.45 GB). All downloads use the same public Zenodo version.
If a download times out, rerun `make generalisation` to reuse completed files.

To restore only the new embeddings, run `make data/generalisation-inputs/vectors`
after `make init`.

See `results/runs/generalisation/verification.json` for the verdict.
The `comparison/` subdirectory contains per-pair results in `per_dataset.csv`,
macro averages in `comparison.csv` and convergence details in `summary.json`.
The `Magellan` rows use the same ten candidates per query as the embedding
matchers. Local CPU workers generate the features from the tables.
For a second run with the same inputs, choose a fresh destination.

```bash
make run_module module="bash scripts/generalisation.sh --output-dir results/runs/repeat"
```

## Run only Magellan + ZeroER

After `make init`, run the ten fits directly from the public Zenodo release.
The command downloads the tables and KaLM record embeddings (about 2.2 GB),
builds the top-ten lists and generates the features locally on CPU.

```bash
make generalisation-magellan
```

The command reuses verified local inputs. A standalone run restores the
additional pairs' KaLM vectors under `data/generalisation-inputs/vectors-blocker/`.
To reuse the two `candidates/` directories from a previous run and skip
all vector downloads, use the following command instead.

```bash
make run_module module="bash scripts/generalisation.sh --magellan-only --candidates-from results/runs/generalisation"
```

Results go to `results/runs/generalisation-magellan/` by default. Pass
`--workers N` to change the number of feature workers (default 4).

## Frozen protocol

1. Rank the original single-encoder rules by mean F1 over the five primary
   candidate lists. The [selection audit](../utils/generalisation_selection.py)
   checks 960 rules against the original tables, including 300 LLR rules.
   The four winners use greedy one-to-one assignment with LLR ≥ −5.
2. The original fits used different settings across pairs. Freeze the most
   frequent joint setting from the 20 selected fits, used in eight of them.
   Use sum initialisation at 0.5, `c_bay=0`, soft EM, missing fields ignored
   and tolerance 0.00001.
3. Use the original KaLM-Gemma3-12B blocker for every method. Search the
   larger catalog by exact inner product on normalised vectors, taking ten
   neighbours per record of the smaller catalog. The choice of ten follows
   the [embedding benchmark](https://arxiv.org/pdf/2304.12329#page=6).
   The primary depths for FZ, DA, DS, AB and AG were 1, 1, 6, 2 and 4.
   Refit those pairs at ten for a comparable baseline.
4. Fit each embedding matcher separately on each pair without retuning.
   The controls use four same-encoder record cosines and KaLM record cosine.
5. Build [Magellan-style features](../data/features/strings.py) from the
   shared fields. Use the original field preparation for the first five
   pairs and the aligned table columns for the other five. Exclude IDs
   and known leakage fields, fill missing comparisons with zero and remove
   constant features. Fit [B-code](../exp/baselines.py) once per pair.
   Rank by the last E-step posterior and assign greedily one-to-one
   without a cutoff. Retain the last scores if the fit reaches 40 iterations.

The replay saves predictions before evaluating against the gold links.
The [reference counts](../results/reference/generalisation.csv) cover ten
decisions per dataset, including the Magellan baseline.

The five additional pairs follow [Table 2(a)](https://arxiv.org/pdf/2304.12329#page=5).
The [source manifest](../data/generalisation-inputs.json) pins the pyJedAI revision,
CSV hashes and field mappings. Use original row order and shared fields only.
Keep records with no observed shared fields. D10 shares only title and starring.
The original cohort uses this repository’s published benchmark versions.

## Verify the replay

The local Docker replay returned 32 different candidate pairs out of 420,280.
For D5, only the order changed. D6, D7 and D10 replaced 18, five and nine
pairs respectively. D8 was identical. Recomputing cosine in float64 gave
an absolute difference below 0.00000042 at every changed rank. The local
search retrieved one additional true link on D10.

The verifier checks the complete reference, including ordered candidate
hashes. It also recognises
the [documented Docker run](../results/reference/generalisation_docker.csv)
when all 50 target decisions agree with that run and all 50 original
decisions remain identical. Magellan-only runs check the ten corresponding
rows. The verifier reports which run matched in `verification.json`.
Pass `--require-reference` to require the primary candidate hashes and counts.

## Regenerate embeddings (optional)

The [CPU replay](../exp/replay_generalisation.py) runs the
[fits](../exp/generalisation.py) directly from the public embeddings.
To regenerate the embeddings, first prepare the source tables in a fresh directory.

```bash
python3 -m data.generalisation --download --output-dir downloads/tables
```

The [encoding notebook](../notebooks/generalisation.ipynb)
expects the ten catalog CSVs in a flat `zeroerpp-generalisation-inputs` mount.
For example, copy `downloads/tables/D5/left.csv` as `D5_left.csv`. Adjust
`mount()` and `checkpoint()` for your Kaggle inputs. Use the default selection
on an RTX PRO 6000 for the decoders, then run `SELECT = ["e5_large_v2"]`
on a T4 with Internet access. Check both `run-status.json` files for failures.
Compare the reconstructed arrays with the [release manifest](../data/generalisation-manifest.json).
New encoder logs contain fresh timings and will have different hashes.
