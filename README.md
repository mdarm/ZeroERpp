# ZeroER++

ZeroER++ uses record and field embeddings with [ZeroER](https://doi.org/10.1145/3318464.3389743)
to match records across catalogs.

## Quick start

Run from the repository root with Docker and Make. The example downloads
58 MB and checks one Fodors–Zagats run on CPU.

The scripts download the [ZeroER++ dataset](https://doi.org/10.5281/zenodo.25582807)
from Zenodo without an account or token.

```bash
make init
make reviewer-example
```

Expect 200 blocking settings, 10 tuning trials and 95 matching rows.
The example returns 103 correct links in 105 predictions, 112 gold links
and F1 0.94931. Each run gets a new directory under `results/reviewer-example/`.

## Replicate the experiments

After `make init`, choose a run. Only embedding generation needs a GPU.

| Experiment | Command | Inputs and output |
| --- | --- | --- |
| Original five pairs, all 20 encoders | `make download` then `make reproduce` | 975 inputs, 67.95 GB. See `results/runs/reports/report.json`. |
| Four embedding matchers and Magellan + ZeroER | `make generalisation` | About 30 GB of downloads. See `results/runs/generalisation/verification.json`. |
| Magellan + ZeroER alone, all ten pairs at k=10 | `make generalisation-magellan` | About 2.2 GB from Zenodo. See `results/runs/generalisation-magellan/comparison/`. |
| Supplementary record timings | `make record-timings` | Recompute medians from the [timing evidence](verification/record-timings/). No downloads. |

The [generalisation guide](verification/generalisation.md) covers disk
requirements, rerunning Magellan alone and verifying all 100 decisions
across ten dataset pairs.

For CPU matching outside Docker, install [requirements.txt](requirements.txt)
and then run `python -m pip install --no-deps pyjedai==0.3.6`.

The [download script](scripts/download.sh) checks existing inputs and fetches
missing archives. Filters select which files to install. An archive can
contain several datasets. Allow 75 GB free for the full original download.

```bash
model=tencent_KaLM-Embedding-Gemma3-12B-2511
make run_module module="bash scripts/download.sh --datasets fodors_zagats --models $model --kind records"
```

## Verify the original run

On the ThinkPad the original offline run took 11 hours 18 minutes. Peak disk
use was 71.69 GB for inputs and outputs, plus 1.53 GB for the Docker image.

`make reproduce` distinguishes exact agreement, documented differences and
unexpected failures. The clean run matched 5,940 tuning trials, 67,158 matching
results and all 22 candidate pools. Two of 20,000 blocking settings differed
by one true link each on ABT–Buy. For strict agreement, run
`make run_module module="bash scripts/report.sh"`. Both modes check the
[ordered candidate files](verification/candidate-pools.sha256).

## Regenerate embeddings (optional)

The [dataset guide](https://zenodo.org/records/25582807/files/README.md)
describes the field mappings, checkpoints and file layout. Its four notebooks
now live in [`notebooks/`](notebooks/) and use Kaggle input paths. They cover
[sentence encoders](notebooks/small-llm-encoding.ipynb),
[decoder models](notebooks/gpu-heavy-final.ipynb),
[generalisation](notebooks/generalisation.ipynb) and
[record timings](notebooks/record-timings.ipynb).

To run the [encoding recipes](data/encoding.py) outside Docker, use a
separate GPU environment.

```bash
python -m pip install -r requirements.txt -r requirements-encoding.txt
python -m data.encoding --data-dir data/benchmarks --output-dir results/regenerated-inputs
```

Pass the new vector directory as `--data-dir` with a fresh `--output-dir`.
Unpinned historical checkpoints can yield different vectors.

## Infrastructure

- KVM virtual machine (embedding creation) — AMD EPYC 9B45 (48 vCPUs),
  181 GB RAM, NVIDIA RTX PRO 6000 Blackwell GPU with 96 GB VRAM.
- Lenovo ThinkPad T16 Gen 3 (original CPU replay) — Intel Core
  Ultra 5 135U (12 cores, 14 threads), 32 GB RAM, Ubuntu 22.04.5 LTS.

## To-do

- [x] Publish the raw datasets, embeddings and timing logs on
  [Zenodo](https://doi.org/10.5281/zenodo.25582807).
- [ ] Compare F1 and runtime for 35 versus 525 fits of fixed beta at width 8
  on the same 6,607 queries.
- [ ] Test whether conflicting model codes help reject false links and
  KaLM agreement helps recover correct links.
- [ ] Use film credits to replace one of the ten candidates per query on D10.
  Count correct links gained and lost after matching.
- [ ] Explain beta architecture to George.
