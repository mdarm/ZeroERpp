# ZeroER++

We tested how blocking, scoring and assignment affect entity matching across
five datasets and twenty encoders. On DBLP–Scholar, one-to-one assignment
reduced F1 from 0.87695 to 0.60524 with the same F2LLM scores and posterior cutoff of 0.5.
[Matching decisions](results/reference/decision_counts.csv.gz)

Within each feature panel, held-out negative log-likelihood selected the mixture
hyperparameters without labels. Development labels selected the blocking settings
and ranked the matching rules. [Blocking sweep](results/reference/blocking_trials.csv.gz)
F2LLM-v2-4B led E5-large-v2 by 0.000079 mean F1 on these five datasets.
The full run writes the ranking to `results/runs/reports/primary_fixed_summary.csv`.

## Run one experiment

Run from the repository root with Docker and Make.

```bash
make init
make reviewer-example
```

Fodors–Zagats requires 58 MB. The check covers 200 blocking and 95 matching
results. Expect 103 correct links in 105 predictions, 112 gold links and F1 0.94931.

## Run all experiments

```bash
make run_module module="python main_zeroer.py download"
make run_module module="bash scripts/reproduce.sh"
```

The 975 inputs (67.95 GB) include precomputed embeddings. On the ThinkPad, the
offline run took 11 hours 18 minutes. Peak sampled disk use was 71.69 GB for
inputs and outputs, plus 1.14 GB for the Docker image. Results go to `results/runs/`.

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

## Download precomputed embeddings

After `make init`, this example downloads the KaLM record and attribute embeddings
for Fodors–Zagats (10 NumPy files, 66.36 MB) into `data/benchmarks/embeddings/`.

```bash
model=tencent_KaLM-Embedding-Gemma3-12B-2511
for kind in records attributes; do
    make run_module module="python main_zeroer.py download --datasets fodors_zagats --models $model --kind $kind"
done
```

Remove both the dataset and model filters to download embeddings for all five
datasets and all twenty encoders.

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

- [ ] Add a results table at the start of this README.
- [ ] Complete the publication draft and discuss next steps with George.
- [ ] Decide whether to extend the paper with experiments on encoder retraining and graph matching.
