"""Check the Fodors–Zagats reviewer results against their published references."""
import argparse
from pathlib import Path

import pandas as pd

from exp.config import MODEL as BLOCKER
from utils.reporting import ILLUSTRATION_MODEL, compare_reference_table
from utils.search_audit import compare_search_rows

ROOT = Path(__file__).resolve().parents[1]
DATASET = "fodors_zagats"
PANEL = "single:" + ILLUSTRATION_MODEL


def _read(path):
    return pd.read_csv(path, keep_default_na=False, float_precision="round_trip")


def _primary_rows(frame):
    return frame.loc[frame.dataset.eq(DATASET) & frame.side.eq("right") & frame.k.eq(1)
                     & frame.panel_name.isin((PANEL, "handcrafted"))]


def verify_example(reports, reference=ROOT / "results/reference",
                   search_reference=ROOT / "data/search-reference.csv.gz"):
    """Compare the complete example outputs to independently scoped publication rows."""
    expected = _read(reference / "blocking_trials.csv.gz")
    expected = expected.loc[expected.dataset.eq(DATASET) & expected.embedding_model.eq(BLOCKER)]
    blocking = _read(reports / "blocking/trials.csv.gz")
    compare_reference_table("blocking_trials", blocking, expected, columns=(
        ["dataset", "embedding_model", "side", "k"],
        ["candidates", "gold_in_candidates", "gold_pairs", "PC", "PQ"]))

    trials = _read(reports / "search_trials.csv")
    compare_search_rows(trials, _primary_rows(_read(search_reference)))
    frames = {name: _read(reports / (name + ".csv.gz"))
              for name in ("fit_configs", "selection_configs", "decision_counts")}
    for name, actual in frames.items():
        expected = _primary_rows(_read(reference / (name + ".csv.gz")))
        compare_reference_table(name, actual, expected)

    decisions = frames["decision_counts"]
    headline = decisions.loc[decisions.panel_name.eq(PANEL) & decisions.score_name.eq("llr")
                             & decisions.decoder.eq("greedy") & decisions.rule.eq("fixed")
                             & decisions.threshold_json.eq("-5.0")].squeeze(axis=0)
    return (f"{len(blocking)} blocking settings, {len(trials)} tuning trials and "
            f"{len(decisions)} matching rows verified.\n"
            f"{headline.tp} correct links among {headline.predicted} predictions, "
            f"{headline.n_gold} gold links, F1 {headline.f1:.5f}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, help="reviewer run's reports directory")
    print(verify_example(parser.parse_args().reports))
