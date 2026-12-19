"""Reproduce the two cohorts using the released vectors and verify every decision count."""
import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from data.benchmarks import DATASETS as ORIGINAL
from data.download import download_data, verify_data
from data.generalisation import DATASETS as TARGET, prepare
from data.generalisation_release import DEFAULT_MANIFEST, download, unpack
from data.generalisation_vectors import run as verify_vectors
from exp.config import BENCH_DIR
from exp.generalisation import MATCHERS, run as fit
from utils.generalisation_report import run as compare
from utils.generalisation_selection import REFERENCE, audit


KEY = ["cohort", "dataset", "model", "score"]
COUNTS = ["side", "k", "candidates", "candidate_sha256", "gold_in_candidates", "n_gold",
          "decoder", "cutoff", "predicted", "tp", "fp", "fn", "n_iter", "converged"]


def check(comparison, reference=REFERENCE / "generalisation.csv", *, docker_reference=None):
    """Compare entire runs. Never combine decisions from different reference runs."""
    def read(path, size):
        frame = pd.read_csv(path, usecols=KEY + COUNTS, dtype=str, keep_default_na=False)
        if frame.duplicated(KEY).any() or len(frame) != size:
            raise ValueError(f"Expected {size} distinct decisions in {path}")
        return frame.set_index(KEY)[COUNTS].sort_index()

    actual = read(Path(comparison) / "per_dataset.csv", 90)
    expected = read(reference, 90)
    if actual.equals(expected):
        return "Kaggle reference"
    if docker_reference is not None:
        # The local CPU changed the order of near-tied float32 neighbours.
        # Verify the original cohort unchanged, plus all 45 local target rows.
        target = read(docker_reference, 45)
        if not target.index.equals(expected.loc[["target"]].index):
            raise ValueError("Invalid Docker reference keys")
        alternate = pd.concat([expected.loc[["original"]], target]).sort_index()
        if actual.equals(alternate):
            return "documented Docker replay with different candidate hashes"
    differences = actual.compare(expected) if actual.index.equals(expected.index) else None
    raise AssertionError(f"Unexpected generalisation decisions or candidate hashes\n{differences}")


def replay(run_dir, output_dir, data_dir, original_dir, download_original, require_kaggle=False,
           download_vectors=False):
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh --output-dir to preserve {output_dir}")
    selection = audit()
    if download_vectors and not run_dir.exists():
        cache = Path("downloads/generalisation-v1")
        download(cache)
        unpack(cache, run_dir, public=True)
    if not data_dir.exists():
        prepare(None, data_dir)
    verify_vectors(run_dir, data_dir, verify_manifest=DEFAULT_MANIFEST)
    if download_original:
        download_data(models=MATCHERS, data_root=original_dir)
    verify_data(models=MATCHERS, data_root=original_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    original, target = output_dir / "original", output_dir / "target"
    with threadpool_limits(limits=1):
        fit(original_dir, original, ORIGINAL)
        fit(data_dir, target, TARGET, embedding_dir=run_dir / "embeddings")
    comparison = output_dir / "comparison"
    summary = compare(comparison, data_dir, original, target, original_dir)
    alternate = None if require_kaggle else REFERENCE / "generalisation_docker.csv"
    verdict = check(comparison, docker_reference=alternate)
    (output_dir / "verification.json").write_text(json.dumps({"matched": verdict}, indent=2) + "\n")
    print(summary[["model", "score", "original_f1", "target_f1", "target_minus_original_f1",
                   "grouped_target_f1"]].to_string(index=False))
    print(f"Verified 90 decisions on ten candidate sets against the {verdict}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("data/generalisation-inputs/vectors"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/generalisation-inputs/tables"))
    parser.add_argument("--original-dir", type=Path, default=Path(BENCH_DIR))
    parser.add_argument("--download-vectors", action="store_true",
                        help="Download and restore the public embeddings if --run-dir is missing")
    parser.add_argument("--download-original", action="store_true",
                        help="Download missing inputs for the five original pairs")
    parser.add_argument("--require-kaggle", action="store_true", help="Require the Kaggle target hashes and counts")
    parser.add_argument("--output-dir", type=Path, default=Path("results/runs/generalisation"))
    replay(**vars(parser.parse_args()))
