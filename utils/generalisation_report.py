"""Audit frozen decisions and compare the two sets of five datasets.

--data-dir contains the prepared target tables, or the original tables for an
original-only audit. With both runs, --original-data-dir additionally replays
the original predictions. Otherwise the original comparison uses its checked
report and CSVs. No model is fitted and no embedding files are needed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.benchmarks import DATASETS as ORIGINAL
from data.download import MANIFEST as ORIGINAL_MANIFEST
from data.encoding import sha256
from data.generalisation import DATASETS as TARGET, MANIFEST
from exp.generalisation import (BLOCKER, EM, IDS, K, KALM_CUTOFF, LLR_CUTOFF,
                                MAGELLAN, MAGELLAN_EM, MATCHERS)


KEY = ["model", "score", "cutoff"]
KPIS = ["precision", "recall", "f1"]
SHARED = ("D5", "D6", "D7")
MAGELLAN_RULE = {(MAGELLAN, "legacy_posterior"): (None, "keep")}
RULES = {(BLOCKER, "record_cos"): (KALM_CUTOFF, "record_keep"), **MAGELLAN_RULE}
for model in MATCHERS:
    RULES[model, "llr"] = (LLR_CUTOFF, "llr_keep")
    RULES[model, "record_cos"] = (None, "record_keep")


def _check(actual, expected, label):
    """Counts, keys and masks are exact. CSV and JSON round floats differently."""
    for key, value in expected.items():
        got = actual[key]
        if isinstance(value, float):
            if isinstance(got, (int, float)) and np.isclose(got, value, atol=1e-12, rtol=0):
                continue
        elif got == value:
            continue
        raise ValueError(f"{label} {key}: expected {value}, got {got}")


def _read_inputs(root, name, original):
    if original:
        digests = {Path(r["path"]).stem: r["sha256"]
                   for r in json.loads(ORIGINAL_MANIFEST.read_text())["files"]
                   if r["kind"] == "raw" and r["dataset"] == name}
    else:
        digests = {s: MANIFEST["datasets"][name][s]["prepared_sha256"]
                   for s in ("left", "right", "matches")}
    tables = []
    for side in ("left", "right", "matches"):
        path = root / name / f"{side}.csv"
        if sha256(path) != digests[side]:
            raise ValueError(f"Input checksum mismatch for {path}")
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if side == "matches":
            gold = set(frame[IDS].itertuples(index=False, name=None))
        else:
            tables.append(pd.Index(frame.id))
    return tables, gold


def _greedy(scores, eligible, positions, cutoff):
    """Independent replay, including inclusive cutoffs and positional tie order."""
    if not np.isfinite(scores).all() or eligible.dtype != bool:
        raise ValueError("Invalid scores or eligibility")
    active = np.flatnonzero(eligible if cutoff is None else eligible & (scores >= cutoff))
    left, right = positions
    order = np.lexsort((right[active], left[active], -scores[active]))
    used_l, used_r = set(), set()
    keep = np.zeros(len(scores), dtype=bool)
    for i in active[order]:
        if left[i] not in used_l and right[i] not in used_r:
            keep[i] = True
            used_l.add(left[i])
            used_r.add(right[i])
    return keep


def _audit_dataset(run_dir, data_dir, name, original, rows, models):
    tables, gold = _read_inputs(data_dir, name, original)
    path = run_dir / "candidates" / f"{name}.csv"
    ids = pd.read_csv(path, dtype=str, keep_default_na=False)
    positions = [table.get_indexer(ids[column]) for table, column in zip(tables, IDS)]
    n, m = map(len, tables)
    side = int(n > m)
    if (list(ids) != IDS or ids.duplicated().any() or any((x < 0).any() for x in positions)
            or not np.all(np.bincount(positions[side], minlength=min(n, m)) == K)):
        raise ValueError(f"{name}: expected {K} distinct partners per query")
    truth = np.fromiter((p in gold for p in ids.itertuples(index=False, name=None)), bool)
    hits, total = int(truth.sum()), len(gold)
    shared = dict(side=("left", "right")[side], k=K, n_left=n, n_right=m,
                  candidates=len(ids), candidate_sha256=sha256(path), n_gold=total,
                  gold_in_candidates=hits, blocked_out=total-hits, PC=hits/total,
                  PQ=hits/len(ids), RR=1-len(ids)/(n*m))
    for model in models:
        scores = pd.read_parquet(run_dir / "scores" / f"{name}__{model}.parquet")
        label = f"{name} {model}"
        if not np.array_equal(ids.to_numpy(), scores[IDS].to_numpy()):
            raise ValueError(f"{label}: score IDs differ from candidates")
        if model == MAGELLAN:
            posterior = scores["legacy_posterior"]
            if posterior.dtype.kind != "f" or not posterior.between(0., 1.).all():
                raise ValueError(f"{label}: invalid legacy posterior")
            # B-code fills missing features with zero. Every pair can be assigned.
            eligible = {"legacy_posterior": np.ones(len(ids), dtype=bool)}
        else:
            eligible = {"record_cos": scores.record_present.to_numpy()}
        if model in MATCHERS:
            if not np.array_equal(scores.eligible, scores.n_blocks > 0):
                raise ValueError(f"{label}: inconsistent eligibility")
            if not scores.p_match.between(0., 1.).all():
                raise ValueError(f"{label}: invalid posterior")
            eligible["llr"] = scores.eligible.to_numpy()
        for score, active in eligible.items():
            cutoff, mask = RULES[model, score]
            keep = _greedy(scores[score].to_numpy(), active, positions, cutoff)
            if scores[mask].dtype != bool or not np.array_equal(keep, scores[mask]):
                raise ValueError(f"{label}: inconsistent {mask} predictions")
            tp, count = int(truth[keep].sum()), int(keep.sum())
            _check(rows[name, model, score], dict(shared, predicted=count, tp=tp, fp=count-tp,
                   fn=total-tp, missed_after_blocking=hits-tp, precision=tp/count if count else 0.,
                   recall=tp/total, f1=2*tp/(count+total)), label)


def _same_table(actual, expected, keys, label):
    def ordered(frame):
        # A Magellan-only cutoff column is entirely null in JSON and NaN in CSV.
        frame = frame.astype({"cutoff": float})
        return frame.set_index(keys).sort_index().sort_index(axis=1)
    try:
        pd.testing.assert_frame_equal(ordered(actual), ordered(expected), check_dtype=False,
                                      check_exact=False, rtol=0, atol=1e-12)
    except AssertionError as error:
        raise ValueError(f"{label} differs from reported results") from error


def verify(run_dir, data_dir, *, original=False):
    """Require either the full comparison or the five Magellan fits on their own."""
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "report.json").read_text())
    datasets = ORIGINAL if original else TARGET
    attributes = {d: s["attributes"] for d, s in datasets.items()}
    only = report.get("magellan_only")
    if not isinstance(only, bool):
        raise ValueError("Expected a Boolean magellan_only flag")
    rules = MAGELLAN_RULE if only else RULES
    _check(report, dict(blocker=BLOCKER, query="smaller", k=K, attributes=attributes,
                        matchers=[] if only else list(MATCHERS), magellan_em=MAGELLAN_EM,
                        em=None if only else EM, missing=None if only else "ignore"), "protocol")
    rows = {(r["dataset"], r["model"], r["score"]): r for r in report["metrics"]}
    if len(rows) != len(report["metrics"]) or set(rows) != {
            (d, m, s) for d in datasets for m, s in rules}:
        raise ValueError("Missing, duplicate or unexpected decisions")
    for (name, model, score), row in rows.items():
        cutoff, mask = rules[model, score]
        _check(row, dict(decoder="greedy", cutoff=cutoff, mask=mask), f"{name} {model}")
        if model == MAGELLAN:
            n_iter = row.get("n_iter")
            if (not isinstance(row.get("converged"), bool) or type(n_iter) is not int
                    or not 1 <= n_iter <= MAGELLAN_EM["max_iter"]):
                raise ValueError(f"{name} {model}: invalid EM diagnostics")
    if not original and not data_dir:
        raise ValueError("Target audit requires the prepared tables")
    if data_dir:
        models = (MAGELLAN,) if only else (BLOCKER, *MATCHERS, MAGELLAN)
        for name in datasets:
            _audit_dataset(run_dir, Path(data_dir), name, original, rows, models)

    metrics = pd.DataFrame(report["metrics"])
    macro = metrics.groupby(KEY, dropna=False, as_index=False)[KPIS].mean()
    _same_table(pd.DataFrame(report["macro"]), macro, KEY, "macro")
    for file, frame, keys in (("metrics.csv", metrics, ["dataset", *KEY]), ("macro.csv", macro, KEY)):
        _same_table(pd.read_csv(run_dir / file), frame, keys, file)
    return metrics


def run(output_dir, data_dir, original=None, target=None, original_data_dir=None):
    if not (original or target):
        raise ValueError("Specify --original or --target or both")
    tables, means = [], {}
    summary = dict(schema="zeroerpp-generalisation-comparison-v1", runs={})
    for label, path, inputs in (("original", original, original_data_dir if target else data_dir),
                                ("target", target, data_dir)):
        if not path:
            continue
        frame = verify(path, inputs, original=label == "original")
        by_rule = frame.groupby(KEY, dropna=False, sort=False)
        means[label] = by_rule[KPIS].mean()
        frame["f1_macro_contribution"] = frame.f1 / frame.dataset.nunique()
        blocking = frame.drop_duplicates("dataset")
        fits = frame[frame.score.isin(["llr", "legacy_posterior"])]
        summary["runs"][label] = dict(report_sha256=sha256(Path(path) / "report.json"),
            predictions_replayed=bool(inputs), decisions=len(frame), fits=len(fits),
            unconverged=fits.loc[fits.converged.eq(False), ["dataset", "model"]].to_dict("records"),
            blocking_macro=blocking[["PC", "PQ", "RR"]].mean().to_dict())
        if label == "target":
            summary["weighting"] = ("The five datasets have equal weight. D5, D6 and D7 share "
                "catalogs and contribute 60% of the target mean. The grouped sensitivity mean "
                "gives their average, D8 and D10 one third each.")
            frame["group"] = frame.dataset.replace(dict.fromkeys(SHARED, "D5-D7"))
            grouped = frame.groupby([*KEY, "group"], dropna=False)[KPIS].mean()
            means["shared_D5_D7"] = grouped.xs("D5-D7", level="group")
            means["grouped_target"] = grouped.groupby(level=[0, 1, 2], dropna=False).mean()
        tables.append(frame.assign(cohort=label))
    if original and target:
        if len(means["original"]) != len(means["target"]):
            raise ValueError("Cannot compare full and Magellan-only runs")
        means["target_minus_original"] = means["target"] - means["original"]
    comparison = pd.concat([frame.add_prefix(label + "_") for label, frame in means.items()],
                           axis=1).reset_index()
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(dest / "comparison.csv", index=False)
    pd.concat(tables, ignore_index=True).to_csv(dest / "per_dataset.csv", index=False)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--original", "--target", "--original-data-dir", "--data-dir", "--output-dir"):
        parser.add_argument(flag, type=Path, required=flag in ("--data-dir", "--output-dir"))
    print(run(**vars(parser.parse_args())).to_string(index=False))
