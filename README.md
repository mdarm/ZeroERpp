# ZeroER++

Experiments - built on ZeroER - using embeddings from LLMs to match
records that describe the same entity across catalogs. [Original ZeroER paper](https://doi.org/10.1145/3318464.3389743)

pyJedAI builds the [weighted graph](models/matcher.py) from ZeroER probabilities
of at least 0.5. The [threshold and greedy rules](utils/decisions.py) use the
full candidate scores independently.

## Download data

From the repository root, build the Docker image with Make.

```bash
make init
```

For matching outside Docker, install [requirements.txt](requirements.txt) first,
then run `python -m pip install --no-deps pyjedai==0.3.6`. This keeps the paper’s
NumPy and pandas versions while installing only the dependencies used for matching.

The [single experiment](#run-one-experiment) downloads its own 58 MB of inputs.
For the full run, download all 975 inputs (67.95 GB), including precomputed embeddings.

```bash
make run_module module="python main_zeroer.py download"
```

This example downloads just the KaLM record and attribute embeddings for Fodors–Zagats
(10 NumPy files, 66.36 MB) into `data/benchmarks/embeddings/`.

```bash
model=tencent_KaLM-Embedding-Gemma3-12B-2511
for kind in records attributes; do
    make run_module module="python main_zeroer.py download --datasets fodors_zagats --models $model --kind $kind"
done
```

Remove both the dataset and model filters to download embeddings for all five
datasets and all twenty encoders.

## Run one experiment

```bash
make reviewer-example
```

The Fodors–Zagats check covers 200 blocking and 95 matching
results. Expect 103 correct links in 105 predictions, 112 gold links and F1 0.94931.

## Run all experiments

```bash
make run_module module="bash scripts/reproduce.sh"
```

On the ThinkPad, the original offline run took 11 hours 18 minutes. Peak sampled
disk use was 71.69 GB for inputs and outputs. Allow another 1.53 GB for the
current Docker image. Results go to `results/runs/`.

## Verification

The report distinguishes exact agreement, documented differences and unexpected failure.
The clean run matched 5,940 tuning trials, 67,158 matching results and all
22 candidate pools. Two of 20,000 blocking settings differed by one true link
each on ABT–Buy. Each full run writes its verdict to `results/runs/reports/report.json`.

For strict agreement, run `make run_module module="bash scripts/report.sh"`.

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

To run the same recipes from the command line, use a separate GPU environment.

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
- Lenovo ThinkPad T16 Gen 3 (all stages after embedding creation) — Intel Core
  Ultra 5 135U (12 cores, 14 threads), 32 GB RAM, Ubuntu 22.04.5 LTS.

## To-do

### Publication

- [ ] Finish the draft and agree on the paper’s scope with George.
- [ ] Add a results table at the top of this README.
- [ ] Check the paper’s links against the release. Test that both verification
  modes reject candidate checksum mismatches.

### Core experiments in priority order

- [ ] Set aside independent organization and music catalogs before development.
- [ ] Compare one versus five frozen Harrier candidates with the same ZeroER++ fit.
  Count links gained and lost when a lexical match or Harrier’s sixth choice
  replaces the fifth.
- [ ] Mask a field on both sides before retrieval. Train Harrier’s adapters and
  NN-ZeroER to predict it, together and separately. Include a frozen baseline.
- [ ] Test transfer against local ZeroER++ on the reserved catalogs before and
  after giving both the same budget for unlabeled adaptation. Report F1 and cost.
  Compare partner choices at fixed link counts per query.

### Follow-up experiments

- [ ] If queries compete for partners, train with and without gradients through assignment.
- [ ] Test Qwen3-Embedding-4B cosine on the same candidates. Compare blockers at
  equal cost if retrieval limits recall.
- [ ] If inference is costly, test whether a neural ODE finds the same links faster.
- [ ] Test quantized Qwen4-35B on ambiguous matches. Compare judging each pair
  separately with choosing A, B or neither.
- [ ] Revisit Astra and Theta edits only if Harrier consistently misranks partners.
