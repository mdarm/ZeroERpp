"""Reconstruct the frozen choices from the original publication tables.

Run python -m utils.generalisation_selection. Gold ranks rules on the five
original primary lists. The replay's depth of ten is a separate design choice.
"""
from collections import Counter, defaultdict
import csv
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import mean

from exp import generalisation as frozen
from exp.protocol import MODELS, PRIMARY_CELLS, THRESHOLDS


REFERENCE = Path(__file__).resolve().parents[1] / "results" / "reference"


def _primary(table):
    with gzip.open(REFERENCE / f"{table}.csv.gz", "rt") as source:
        for row in csv.DictReader(source):
            cell = row["dataset"], row["side"], int(row["k"])
            if cell in PRIMARY_CELLS and row["panel_name"].startswith("single:"):
                yield row["dataset"], row["panel_name"].removeprefix("single:"), row


def _ranking():
    # Each single-model record_cos:mean duplicates its own record cosine.
    scores = defaultdict(dict)
    for dataset, model, row in _primary("decision_counts"):
        if (row["role"] != "selected" or row["selection"] != "cv_nll"
                or row["uses_gold"] != "0" or row["score_name"] == "record_cos:mean"):
            continue
        score = "record_cos" if row["score_name"] == "record_cos:" + model else row["score_name"]
        rule = model, score, row["decoder"], json.loads(row["threshold_json"])
        f1 = 2 * int(row["tp"]) / (int(row["predicted"]) + int(row["n_gold"]))
        if dataset in scores[rule] or not isclose(f1, float(row["f1"]), rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Duplicate or inconsistent decision for {dataset} {rule}")
        scores[rule][dataset] = f1
    expected = set()
    for model in MODELS:
        for score in ("llr", "posterior", "record_cos", "attribute_cos:mean"):
            cuts = THRESHOLDS[score if score in THRESHOLDS else "cosine"]
            expected.add((model, score, "greedy", None))
            expected.update((model, score, decoder, t) for t in cuts for decoder in ("threshold", "greedy"))
    if scores.keys() != expected or any(len(v) != len(PRIMARY_CELLS) for v in scores.values()):
        raise ValueError("Incomplete or unexpected single-encoder rule grid")
    return sorted(((key, mean(v.values())) for key, v in scores.items()), key=lambda x: -x[1])


def _settings():
    counts = Counter()
    seen = set()
    for dataset, model, row in _primary("selection_configs"):
        if model not in frozen.MATCHERS:
            continue
        if (dataset, model) in seen or row["choice_status"] != "selected":
            raise ValueError(f"Duplicate or missing configuration for {dataset} {model}")
        seen.add((dataset, model))
        params = json.loads(row["params_json"])
        counts[params.pop("c_bay"), params.pop("init_statistic")] += 1
        if params != dict(init_threshold=frozen.EM["init_threshold"], max_iter=frozen.EM["max_iter"],
                          tol=frozen.EM["tol"], hard=frozen.EM["hard"], pi_M=frozen.EM["pi_M"],
                          transitivity=frozen.EM["run_trans"], missing="ignore"):
            raise ValueError(f"Unexpected EM parameters for {dataset} {model}")
    mode = frozen.EM["c_bay"], frozen.EM["init_statistic"]
    peak = max(counts.values(), default=0)
    if len(seen) != 20 or counts[mode] != peak or list(counts.values()).count(peak) != 1:
        raise ValueError("Expected 20 selected fits and one shared mode matching the frozen settings")
    return [dict(c_bay=c, init_statistic=start, fits=n) for (c, start), n in counts.most_common()]


def audit():
    if frozen.K != 10:
        raise ValueError("The prescribed replay depth is ten")
    ranking = _ranking()
    llr = [r for r in ranking if r[0][1] == "llr"]
    expected = [(m, "llr", "greedy", frozen.LLR_CUTOFF) for m in frozen.MATCHERS]
    if len(expected) != 4 or [r[0] for r in ranking[:4]] != expected or ranking[:4] != llr[:4]:
        raise ValueError("Top four single-model rules differ from the frozen matchers")
    direct, f1 = next(r for r in ranking if r[0][1] == "record_cos")
    if direct != (frozen.BLOCKER, "record_cos", "greedy", frozen.KALM_CUTOFF):
        raise ValueError("Leading record cosine differs from the frozen control")
    return dict(single_model_rules=len(ranking), llr_rules=len(llr), ranking_uses_original_gold=True,
                llr_cutoff=frozen.LLR_CUTOFF, decoder="greedy",
                winners=[dict(rank=i, model=key[0], macro_f1=value)
                         for i, (key, value) in enumerate(ranking[:4], 1)],
                record_control=dict(model=direct[0], cutoff=direct[3], macro_f1=f1),
                original_fit_settings=_settings(), prescribed_replay_k=frozen.K)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
