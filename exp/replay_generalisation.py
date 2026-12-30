"""Reproduce the two cohorts using the released vectors and verify every decision count."""
import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from data.benchmarks import DATASETS as ORIGINAL
from data.download import download_data, verify_data
from data.generalisation import DATASETS as TARGET, prepare
from data.generalisation_release import DEFAULT_MANIFEST, download, unpack, verify
from data.generalisation_vectors import run as verify_vectors
from exp.config import BENCH_DIR, MODEL as BLOCKER
from exp.generalisation import MAGELLAN, MATCHERS, run as fit
from utils.generalisation_report import run as compare
from utils.generalisation_selection import REFERENCE, audit


KEY = ["cohort", "dataset", "model", "score"]
COUNTS = ["side", "k", "candidates", "candidate_sha256", "gold_in_candidates", "n_gold",
          "decoder", "cutoff", "predicted", "tp", "fp", "fn", "n_iter", "converged"]


def check(comparison, reference=REFERENCE / "generalisation.csv", *, docker_reference=None,
          magellan_only=False):
    """Compare entire runs. Never combine decisions from different reference runs."""
    def read(path, size, *, reference_rows=False):
        frame = pd.read_csv(path, usecols=KEY + COUNTS, dtype=str, keep_default_na=False)
        if reference_rows and magellan_only:
            frame = frame[frame.model == MAGELLAN].copy()
        if frame.duplicated(KEY).any() or len(frame) != size:
            raise ValueError(f"Expected {size} distinct decisions in {path}")
        # A mixed run includes cosine controls without EM iterations, so pandas
        # writes the other iteration counts as floats instead of integers.
        frame["n_iter"] = frame.n_iter.str.replace(r"^(\d+)\.0$", r"\1", regex=True)
        return frame.set_index(KEY)[COUNTS].sort_index()

    size = 10 if magellan_only else 100
    actual = read(Path(comparison) / "per_dataset.csv", size)
    expected = read(reference, size, reference_rows=True)
    if actual.equals(expected):
        return "primary reference"
    if docker_reference is not None:
        # The local CPU changed the order of near-tied float32 neighbours.
        # Verify the original cohort unchanged, plus the complete local target cohort.
        target = read(docker_reference, size // 2, reference_rows=True)
        if not target.index.equals(expected.loc[["target"]].index):
            raise ValueError("Invalid Docker reference keys")
        alternate = pd.concat([expected.loc[["original"]], target]).sort_index()
        if actual.equals(alternate):
            return "documented Docker replay with different candidate hashes"
    differences = actual.compare(expected) if actual.index.equals(expected.index) else None
    raise AssertionError(f"Unexpected generalisation decisions or candidate hashes\n{differences}")


def replay(run_dir, output_dir, data_dir, original_dir, download_original, require_reference=False,
           download_vectors=False, magellan_only=False, candidates_from=None, workers=4):
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh --output-dir to preserve {output_dir}")
    if workers < 1:
        raise ValueError("Use at least one feature worker")
    if candidates_from is not None:
        if not magellan_only:
            raise ValueError("--candidates-from requires --magellan-only")
        for cohort, datasets in (("original", ORIGINAL), ("target", TARGET)):
            for name in datasets:
                path = candidates_from / cohort / "candidates" / f"{name}.csv"
                if not path.is_file():
                    raise FileNotFoundError(path)
    selection = None if magellan_only else audit()
    cache = Path("downloads/generalisation-v1")
    if not data_dir.exists():
        prepare(None, data_dir)
    if not magellan_only:
        if download_vectors and not run_dir.exists():
            download(cache)
            unpack(cache, run_dir)
        verify_vectors(run_dir, data_dir, verify_manifest=DEFAULT_MANIFEST)
        originals = [("all", MATCHERS)]
    else:
        originals = [("raw", [BLOCKER])]
        if candidates_from is None:
            # Keep partial restores separate so a later full replay can install all models.
            if not run_dir.exists():
                run_dir = run_dir.with_name(run_dir.name + "-blocker")
            if download_vectors and not run_dir.exists():
                download(cache, blocker_only=True)
                unpack(cache, run_dir, blocker_only=True)
            verify(run_dir, blocker_only=True)
            originals.append(("records", [BLOCKER]))
    for kind, models in originals:
        if download_original:
            download_data(models=models, data_root=original_dir, kind=kind)
        verify_data(models=models, data_root=original_dir, kind=kind)
    output_dir.mkdir(parents=True, exist_ok=False)
    if selection is not None:
        (output_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    with threadpool_limits(limits=1):
        for cohort, tables, datasets, vectors in (
                ("original", original_dir, ORIGINAL, None),
                ("target", data_dir, TARGET, run_dir / "embeddings")):
            saved = candidates_from / cohort / "candidates" if candidates_from is not None else None
            fit(tables, output_dir / cohort, datasets, embedding_dir=vectors, workers=workers,
                magellan_only=magellan_only, candidate_dir=saved)
    comparison = output_dir / "comparison"
    summary = compare(comparison, data_dir, output_dir / "original", output_dir / "target", original_dir)
    alternate = None if require_reference else REFERENCE / "generalisation_docker.csv"
    verdict = check(comparison, docker_reference=alternate, magellan_only=magellan_only)
    (output_dir / "verification.json").write_text(json.dumps({"matched": verdict}, indent=2) + "\n")
    print(summary[["model", "score", "original_f1", "target_f1", "target_minus_original_f1",
                   "grouped_target_f1"]].to_string(index=False))
    print(f"Verified {len(summary)*10} decisions on ten candidate sets against the {verdict}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("data/generalisation-inputs/vectors"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/generalisation-inputs/tables"))
    parser.add_argument("--original-dir", type=Path, default=Path(BENCH_DIR))
    parser.add_argument("--download-vectors", action="store_true",
                        help="Download and restore the public embeddings if --run-dir is missing")
    parser.add_argument("--download-original", action="store_true",
                        help="Download missing inputs for the five original pairs")
    parser.add_argument("--require-reference", action="store_true", help="Require the primary hashes and counts")
    parser.add_argument("--require-kaggle", dest="require_reference", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=4, help="Parallel Magellan feature workers")
    parser.add_argument("--magellan-only", action="store_true",
                        help="Build KaLM top-ten lists and fit only Magellan + ZeroER")
    parser.add_argument("--candidates-from", type=Path, metavar="PREVIOUS_RUN",
                        help="With --magellan-only, reuse saved lists and skip all vector downloads")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = Path("results/runs") / ("generalisation-magellan" if args.magellan_only
                                                   else "generalisation")
    replay(**vars(args))
