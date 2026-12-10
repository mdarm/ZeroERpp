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

On the ThinkPad, downloading 975 inputs (67.95 GB) took 91 minutes. The offline
run took 11 hours 18 minutes. Peak sampled disk use was 71.69 GB for inputs and
outputs, plus 1.14 GB for the Docker image. Results go to `results/runs/`.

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

Use a separate GPU environment.

```bash
python -m pip install -r requirements.txt -r requirements-encoding.txt
python -m data.encoding --data-dir data/benchmarks --output-dir results/regenerated-inputs
```

Pass the new vector directory as `--data-dir` with a fresh `--output-dir`.
Unpinned historical checkpoints can yield different vectors. [Encoding recipes](data/encoding.py)

## Infrastructure

The original experiments used AWS EC2 `g5.4xlarge` (16 vCPUs, 64 GB RAM, NVIDIA
A10G 24 GB) and `r6i.8xlarge` (32 vCPUs, 256 GB RAM), both on Ubuntu 20.04.6 LTS.
Embedding creation used a KVM VM with an AMD EPYC 9B45 (48 vCPUs), 181 GB RAM
and an NVIDIA RTX PRO 6000 Blackwell with 96 GB VRAM. All subsequent stages
also ran on a Lenovo ThinkPad T16 Gen 3 with an Intel Core Ultra 5 135U
(12 cores, 14 threads), 32 GB RAM and Ubuntu 22.04.5 LTS.
