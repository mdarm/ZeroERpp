# ZeroER++

ZeroER++ uses record and field embeddings with [ZeroER](https://doi.org/10.1145/3318464.3389743)
to match records across catalogs.

## Quick start

Run from the repository root with Docker and Make. The example downloads
58 MB and checks one Fodors–Zagats run. No GPU or Kaggle account is needed.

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
| Original five pairs, all 20 encoders | `make download` then `make reproduce` | 975 public files, 67.95 GB. See `results/runs/reports/report.json`. |
| Four fixed matchers on both cohorts | `make generalisation` | [Public embeddings](https://www.kaggle.com/datasets/michaildarm/zeroerpp-generalisation-embeddings/versions/1) and original inputs, about 30 GB. See `results/runs/generalisation/verification.json`. |
| Supplementary record timings | `make record-timings` | Recompute medians from the [timing evidence](verification/record-timings/). No downloads. |

The [generalisation script](scripts/generalisation.sh) downloads missing
inputs and verifies 90 decisions across ten catalog pairs. To save a second
run in a fresh directory, use the same Docker image.

```bash
make run_module module="bash scripts/generalisation.sh --output-dir results/runs/repeat"
```

See the [generalisation guide](verification/generalisation.md) for disk
requirements and candidate checks.

For a smaller original download, filter by dataset, model and vector type.

```bash
model=tencent_KaLM-Embedding-Gemma3-12B-2511
make run_module module="python main_zeroer.py download --datasets fodors_zagats --models $model --kind records"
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

## Rerun the Optuna studies

Each study tests ten configurations on three record-disjoint splits, then refits
the winner. Use a fresh directory to rerun or the same directory to resume.
[Experiment grid](exp/protocol.py)

```bash
make run_module module="python main_zeroer.py prepare --output-dir results/rerun"
make run_module module="python main_zeroer.py match --workers 4 --output-dir results/rerun"
```

## Regenerate embeddings (optional)

The original notebooks use Kaggle input paths. The decoder models required the
NVIDIA RTX PRO 6000 Blackwell GPU in our experiments.
See the [encoder notebook](scripts/encoding/source/small-llm-encoding.ipynb)
and the [decoder notebook](scripts/encoding/source/gpu-heavy-final.ipynb).

To run the recipes outside Docker, use a separate GPU environment. For CPU
matching, install only [requirements.txt](requirements.txt) and then
`python -m pip install --no-deps pyjedai==0.3.6`.

```bash
python -m pip install -r requirements.txt -r requirements-encoding.txt
python -m data.encoding --data-dir data/benchmarks --output-dir results/regenerated-inputs
```

Pass the new vector directory as `--data-dir` with a fresh `--output-dir`.
Unpinned historical checkpoints can yield different vectors. [Encoding recipes](data/encoding.py)

## Infrastructure

- AWS EC2 `g5.4xlarge` (original experiments) — 16 vCPUs, 64 GB RAM,
  NVIDIA A10G GPU with 24 GB VRAM, Ubuntu 20.04.6 LTS.
- AWS EC2 `r6i.8xlarge` (original experiments) — 32 vCPUs, 256 GB RAM,
  Ubuntu 20.04.6 LTS.
- KVM virtual machine (embedding creation) — AMD EPYC 9B45 (48 vCPUs),
  181 GB RAM, NVIDIA RTX PRO 6000 Blackwell GPU with 96 GB VRAM.
- Lenovo ThinkPad T16 Gen 3 (original CPU replay) — Intel Core
  Ultra 5 135U (12 cores, 14 threads), 32 GB RAM, Ubuntu 22.04.5 LTS.

## To-do

### Public generalisation release

- [x] Publish all 258 embedding arrays, five encoder logs and the [manifest](data/generalisation-manifest.json)
  in one [public Kaggle dataset](https://www.kaggle.com/datasets/michaildarm/zeroerpp-generalisation-embeddings/versions/1).
- [x] Download the public files and verify all 90 decisions on CPU
  without Kaggle credentials or private notebook access.
- [ ] Repeat `make generalisation` from a fresh clone of the GitHub release.

### Replication checks

- [x] Measure ten decoders on both sides of the five original pairs with
  three calls per table. [Timing notebook](scripts/encoding/source/record-timings.ipynb)
- [x] Compare all 100 regenerated arrays with the original vectors.
  [Timing and retrieval checks](verification/record-timings/)
- [x] Prepare the five [additional pairs](data/generalisation-inputs.json)
  and freeze the [four matching rules](exp/generalisation.py).
- [x] Run the [encoders](scripts/encoding/source/generalisation.ipynb) and
  [20 new fits](exp/generalisation.py) on Kaggle. Refit the
  original pairs at the same candidate depth.
- [x] Restore 258 arrays from the original private Kaggle sources
  and verify all 90 decisions. Compute pair-level and grouped averages.
- [x] Test that both verification modes reject candidate checksum mismatches.

### Transfer experiments

- [ ] Reserve independent organization and music catalogs before development.
- [ ] Hold the fit fixed and compare one versus five Harrier candidates. Count
  links gained and lost by replacing rank five with a lexical match or rank six.
- [ ] Mask a field on both sides before retrieval. Compare frozen Harrier,
  adapters, NN-ZeroER and joint training on field prediction.
- [ ] Compare transfer and local fits on the reserved catalogs before and after
  equal unlabeled adaptation. Measure F1, cost and partner choices at fixed link counts.

### Follow-up experiments

- [ ] Test Qwen3-Embedding-4B cosine on the same candidates. If recall limits
  performance, compare blockers at equal cost.
- [ ] If queries compete for partners, test gradients through assignment.
- [ ] If inference is costly, test whether a neural ODE recovers the same links faster.
- [ ] Compare pairwise and A/B/neither judgments by quantized Qwen4-35B on ambiguous matches.
- [ ] Revisit Astra and Theta edits only if Harrier consistently misranks partners.

### Publication

- [ ] Finish the draft and agree on the paper’s scope with George.
- [ ] Archive the tagged code, both sets of embeddings, manifests, encoder logs
  and verification evidence on Zenodo. Cite the versioned DOIs in the paper.
- [ ] Check the paper’s links against the release.
