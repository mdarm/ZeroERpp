"""Fit the four fixed ZeroER++ rules and Magellan + ZeroER on shared KaLM candidates.

Run this module on the new benchmarks, or with --original for a comparable
replay. Only the evaluation pass opens matches.csv, after all predictions
have been written. No search studies are run.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from tempfile import TemporaryFile
from time import perf_counter

import faiss
import numpy as np
import pandas as pd
import scipy
import sklearn

from data.benchmarks import DROP_GROUPS
from data.features.panels import PanelTransform
from data.features.strings import build_zeroer_features
from data.reference import PREP, load_reference_tables
from exp.baselines import BASELINES
from exp.config import MODEL as BLOCKER
from models.matcher import ZeroERMatcher
from models.zeroer import ZeroerModel
from utils.decisions import decode


MATCHERS = ("codefuse-ai_F2LLM-v2-4B", "e5_large_v2",
            "codefuse-ai_F2LLM-v2-14B", "codefuse-ai_F2LLM-v2-8B")
K = 10
LLR_CUTOFF = -5.
KALM_CUTOFF = .8
EM = dict(c_bay=0., init_statistic="sum", init_threshold=.5, max_iter=200,
          tol=1e-5, pi_M=None, hard=False, run_trans=False)
IDS = ["ltable_id", "rtable_id"]
MAGELLAN = "Magellan"
MAGELLAN_EM = BASELINES["B-code"]


def _tables(directory):
    tables = []
    for side in ("left", "right"):
        ids = pd.read_csv(directory / (side + ".csv"), usecols=["id"],
                          dtype=str, keep_default_na=False).id
        if ids.eq("").any() or not ids.is_unique or ids.empty:
            raise ValueError(f"Missing or duplicate IDs in {directory}/{side}.csv")
        tables.append(ids.to_numpy())
    return tables


def _vectors(root, name, model, attribute, sizes):
    base = root / ("attribute" if attribute else "record") / name
    stem = model + ("_" + attribute if attribute else "")
    arrays = [np.load(base / f"{stem}_{side}.npy", mmap_mode="r", allow_pickle=False)
              for side in ("left", "right")]
    for matrix, size in zip(arrays, sizes):
        if (matrix.ndim != 2 or matrix.shape != (size, arrays[0].shape[1])
                or not matrix.shape[1] or matrix.dtype.kind != "f"):
            raise ValueError(f"Invalid vectors or row count for {name} {stem}")
    return arrays


def _block(vectors):
    """Same exact CPU index as exp.blocking.nn_search, with no Optuna import."""
    left, right = [np.array(x, dtype=np.float32, order="C", copy=True) for x in vectors]
    search_start = perf_counter()
    for matrix in (left, right):
        if not np.isfinite(matrix).all():
            raise ValueError("Nonfinite blocker vectors")
        faiss.normalize_L2(matrix)
    side = "left" if len(left) <= len(right) else "right"
    query, target = (left, right) if side == "left" else (right, left)
    if len(target) < K:
        raise ValueError("Index smaller than fixed blocking depth")
    index = faiss.IndexFlatIP(target.shape[1])
    index.add(target)
    _, neighbors = index.search(query, K)
    if (neighbors < 0).any() or (np.diff(np.sort(neighbors, axis=1), axis=1) == 0).any():
        raise ValueError("Missing or repeated neighbors")
    queried = np.repeat(np.arange(len(query)), K)
    pair_rows = (queried, neighbors.ravel()) if side == "left" else (neighbors.ravel(), queried)
    return side, np.column_stack(pair_rows), search_start


def _similarities(vectors, pairs, *, record):
    """Match the original float32 field bank and float64 record cosine."""
    left, right = vectors
    result = np.empty(len(pairs), dtype=np.float64 if record else np.float32)
    present = np.empty(len(pairs), dtype=bool)
    loading = 0.
    for start in range(0, len(pairs), 1024):
        batch = slice(start, start + 1024)
        read_start = perf_counter()
        u = np.asarray(left[pairs[batch, 0]], dtype=np.float32)
        v = np.asarray(right[pairs[batch, 1]], dtype=np.float32)
        loading += perf_counter() - read_start
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError("Nonfinite matching vectors")
        present[batch] = u.any(axis=1) & v.any(axis=1)
        if record:
            dot = np.einsum("ij,ij->i", u, v, dtype=np.float64)
            norm = np.sqrt(np.einsum("ij,ij->i", u, u, dtype=np.float64)
                           * np.einsum("ij,ij->i", v, v, dtype=np.float64))
            result[batch] = np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0)
        else:
            result[batch] = np.einsum("ij,ij->i", u, v)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite pair similarity")
    return result, present, loading


def _fit(model, attributes, values, masks):
    """Use the publication transform and EM core, then score the final M-step."""
    start = perf_counter()
    bank = pd.DataFrame({f"{name}_emb_cos__{model}": x for name, x in values.items()},
                        dtype=np.float32)
    present = pd.DataFrame(masks)
    panel = PanelTransform([model], attributes).fit(bank, present)
    features = panel.transform(bank, present)
    matrix = features.to_numpy()
    prep_seconds = perf_counter() - start
    start = perf_counter()
    fitted, _ = ZeroerModel.run_em(
        similarity_matrixs=(matrix, None, None), feature_names=list(features),
        y_inits=(None, None, None), id_dfs=(None, None, None),
        LR_dup_free=False, LR_identical=False, present=present, **EM)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    scores = fitted.score_components(matrix, present=present)
    score_seconds = perf_counter() - start
    if not 0 < scores["pi"] < 1 or not np.isfinite(scores["log_density"]).all():
        raise ValueError("Collapsed mixture or nonfinite density")
    return scores, dict(preprocessing_seconds=prep_seconds, fit_seconds=fit_seconds,
                        score_seconds=score_seconds, n_features=len(features.columns),
                        n_iter=fitted.n_iter, converged=bool(fitted.converged), pi=scores["pi"])


def _magellan(data_dir, name, pairs, workers):
    """Reproduce B-code on the shared pairs, retaining the last E-step posterior."""
    start = perf_counter()
    if name in PREP:
        left, right = load_reference_tables(name, data_dir)
    else:
        # The target CSVs already contain just the aligned fields and IDs.
        left, right = [pd.read_csv(data_dir / name / f"{side}.csv") for side in ("left", "right")]
    attrs = [a for a in left if a != "id" and a in right and a not in DROP_GROUPS.get(name, ())]
    entities = pd.concat([left[attrs].astype(object), right[attrs].astype(object)], ignore_index=True)
    positions = pairs + [0, len(left)]
    prep = perf_counter() - start
    start = perf_counter()
    features = build_zeroer_features(positions, entities, attrs, dataset_limit=len(left),
                                     drop_zero_variance=False, n_jobs=workers, fast_grams=True)
    feature_seconds = perf_counter() - start
    start = perf_counter()
    # Match the original preparation and loading precision before dropping constants.
    with TemporaryFile() as temp:
        features.to_csv(temp, index=False)
        temp.seek(0)
        features = pd.read_csv(temp)
    if len(features) != len(pairs) or not np.isfinite(features.to_numpy()).all():
        raise ValueError(f"{name}: invalid Magellan features")
    features = features.loc[:, features.nunique() > 1]
    prep += perf_counter() - start
    start = perf_counter()
    matcher = ZeroERMatcher(**MAGELLAN_EM)
    matcher.match_pairs(positions, features)
    fit_seconds = perf_counter() - start
    return matcher.posteriors, dict(preprocessing_seconds=prep, similarity_seconds=feature_seconds,
                                   fit_seconds=fit_seconds, n_features=len(features.columns),
                                   n_iter=int(matcher.model.n_iter), converged=bool(matcher.model.converged),
                                   pi=float(matcher.model.pi_M))


def _saved_pairs(path, tables):
    """Read an earlier run's ordered candidates without accessing vectors or labels."""
    ids = pd.read_csv(path, dtype=str, keep_default_na=False)
    side = int(len(tables[0]) > len(tables[1]))
    if list(ids) != IDS or ids.duplicated().any():
        raise ValueError(f"Invalid candidate IDs in {path}")
    pairs = np.column_stack([pd.Index(t).get_indexer(ids[c]) for t, c in zip(tables, IDS)])
    if (pairs.min(initial=0) < 0 or
            not np.array_equal(pairs[:, side], np.repeat(np.arange(len(tables[side])), K))):
        raise ValueError(f"Expected ordered top-{K} candidates in {path}")
    return ("left", "right")[side], pairs


def _predict(data_dir, output, vectors, name, attributes, workers, candidate_dir, magellan_only):
    if (len(set(attributes)) != len(attributes) or "record" in attributes
            or any(not attr or "_" in attr for attr in attributes)):
        raise ValueError("Expected distinct attribute block names without underscores")
    tables = _tables(data_dir / name)
    sizes = [len(t) for t in tables]
    start = perf_counter()
    if candidate_dir is None:
        blocker = _vectors(vectors, name, BLOCKER, None, sizes)
        side, pairs, search_start = _block(blocker)
        loading, search_seconds = search_start - start, perf_counter() - search_start
    else:
        side, pairs = _saved_pairs(Path(candidate_dir) / f"{name}.csv", tables)
        loading = search_seconds = 0.
    ids = pd.DataFrame({key: table[rows] for key, table, rows in zip(IDS, tables, pairs.T)})
    path = output / "candidates" / f"{name}.csv"
    ids.to_csv(path, index=False)
    evidence = dict(dataset=name, side=side, k=K, n_left=sizes[0], n_right=sizes[1],
                    candidates=len(ids), candidate_sha256=sha256(path.read_bytes()).hexdigest(),
                    blocker_loading_seconds=loading,
                    search_seconds=search_seconds, decisions=[])

    print(f"{name} {MAGELLAN} | {side} k={K} | {len(ids)} candidates", flush=True)
    posterior, stats = _magellan(data_dir, name, pairs, workers)
    if not np.isfinite(posterior).all() or np.any((posterior < 0) | (posterior > 1)):
        raise ValueError(f"{name}: invalid Magellan posterior")
    start = perf_counter()
    keep = decode(pairs, posterior, "greedy", None)
    elapsed = perf_counter() - start
    ids.assign(legacy_posterior=posterior, keep=keep).to_parquet(
        output / "scores" / f"{name}__{MAGELLAN}.parquet", index=False)
    matching = elapsed + sum(stats.get(k, 0.) for k in (
        "preprocessing_seconds", "similarity_seconds", "fit_seconds"))
    evidence["decisions"].append(dict(model=MAGELLAN, score="legacy_posterior", cutoff=None,
        mask="keep", decoder="greedy", decode_seconds=elapsed, matching_seconds=matching, **stats))
    if magellan_only:
        return evidence

    for model in (BLOCKER, *MATCHERS):
        print(f"{name} {model} | {side} k={K} | {len(ids)} candidates", flush=True)
        values, masks = {}, {}
        record_cost, field_cost = {}, {}
        for field in ["record"] + ([] if model == BLOCKER else attributes):
            record = field == "record"
            start = perf_counter()
            arrays = blocker if model == BLOCKER else _vectors(
                vectors, name, model, None if record else field, sizes)
            mapped = perf_counter()
            values[field], masks[field], loading = _similarities(arrays, pairs, record=record)
            cost = record_cost if record else field_cost
            cost["loading_seconds"] = cost.get("loading_seconds", 0.) + (mapped - start) + loading
            compute = perf_counter() - mapped - loading
            cost["similarity_seconds"] = cost.get("similarity_seconds", 0.) + compute
        saved = ids.assign(record_cos=values["record"], record_present=masks["record"])
        rules = [("record_cos", KALM_CUTOFF if model == BLOCKER else None,
                  "record_keep", "record_present", record_cost)]
        if model != BLOCKER:
            scores, diagnostics = _fit(model, attributes, values, masks)
            diagnostics.update({k: v + field_cost.get(k, 0.) for k, v in record_cost.items()})
            saved = saved.assign(llr=scores["llr"], p_match=scores["p_match"],
                                 n_blocks=scores["n_blocks"], eligible=scores["n_blocks"] > 0)
            rules.append(("llr", LLR_CUTOFF, "llr_keep", "eligible", diagnostics))
        for score, cutoff, column, eligible, detail in rules:
            start = perf_counter()
            keep = decode(pairs, saved[score], "greedy", cutoff, saved[eligible])
            elapsed = perf_counter() - start
            saved[column] = keep
            matching = elapsed + sum(detail.get(k, 0.) for k in (
                "similarity_seconds", "preprocessing_seconds", "fit_seconds", "score_seconds"))
            evidence["decisions"].append(dict(model=model, score=score, cutoff=cutoff,
                mask=column, decoder="greedy", decode_seconds=elapsed,
                matching_seconds=matching, **detail))
        saved.to_parquet(output / "scores" / f"{name}__{model}.parquet", index=False)
    return evidence


def _evaluate(data_dir, output, evidence):
    name = evidence["dataset"]
    gold = pd.read_csv(data_dir / name / "matches.csv", dtype=str, keep_default_na=False)
    if list(gold) != IDS or gold.empty or gold.duplicated().any():
        raise ValueError(f"Expected unique, nonempty pairs for {name}")
    for column, ids in zip(IDS, _tables(data_dir / name)):
        if not gold[column].isin(ids).all():
            raise ValueError(f"Unknown gold ID in {name} {column}")
    ids = pd.read_csv(output / "candidates" / f"{name}.csv", dtype=str, keep_default_na=False)
    is_gold = pd.MultiIndex.from_frame(ids).isin(pd.MultiIndex.from_frame(gold))
    hits, total = int(is_gold.sum()), len(gold)
    common = {key: value for key, value in evidence.items() if key != "decisions"}
    common.update(gold_in_candidates=hits, n_gold=total, PC=hits / total, PQ=hits / len(ids),
                  RR=1 - len(ids) / (common["n_left"] * common["n_right"]))
    for decision in evidence["decisions"]:
        saved = pd.read_parquet(output / "scores" / f"{name}__{decision['model']}.parquet")
        if not np.array_equal(ids.to_numpy(), saved[IDS].to_numpy()):
            raise ValueError("Candidate IDs and saved predictions differ")
        keep = saved[decision["mask"]].to_numpy(dtype=bool)
        tp, n = int((is_gold & keep).sum()), int(keep.sum())
        yield dict(**common, **decision, predicted=n, tp=tp, fp=n-tp, fn=total-tp,
                   blocked_out=total-hits, missed_after_blocking=hits-tp,
                   precision=tp/n if n else 0., recall=tp/total, f1=2*tp/(n+total))


def run(data_dir, output_dir, datasets, *, embedding_dir=None, workers=1,
        magellan_only=False, candidate_dir=None):
    """Run all fits before evaluation. Input vectors follow data.encoding naming."""
    root, output = Path(data_dir), Path(output_dir)
    vectors = Path(embedding_dir) if embedding_dir else root / "embeddings"
    if not datasets:
        raise ValueError("Select at least one dataset")
    if workers < 1:
        raise ValueError("Use at least one feature worker")
    (output / "candidates").mkdir(parents=True)
    (output / "scores").mkdir()
    attributes = {name: list(spec["attributes"] if isinstance(spec, dict) else spec)
                  for name, spec in datasets.items()}
    only = magellan_only or candidate_dir is not None
    predictions = [_predict(root, output, vectors, name, attrs, workers, candidate_dir, only)
                   for name, attrs in attributes.items()]
    rows = [row for item in predictions for row in _evaluate(root, output, item)]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "metrics.csv", index=False)
    means = metrics.groupby(["model", "score", "cutoff"], dropna=False, sort=False)[
        ["precision", "recall", "f1"]].mean().reset_index()
    means.to_csv(output / "macro.csv", index=False)
    environment = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                       faiss=faiss.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                       faiss_threads=faiss.omp_get_max_threads())
    report = dict(blocker=BLOCKER, k=K, query="smaller", em=None if only else EM,
                  missing=None if only else "ignore", magellan_only=only, magellan_em=MAGELLAN_EM,
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  environment=environment,
                  matchers=[] if only else MATCHERS, attributes=attributes, metrics=rows,
                  macro=json.loads(means.to_json(orient="records", double_precision=15)))
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, help="Defaults to DATA_DIR/embeddings")
    parser.add_argument("--original", action="store_true", help="Replay the original five datasets")
    parser.add_argument("--datasets", nargs="+")
    args = parser.parse_args()
    if args.original:
        from data.benchmarks import DATASETS
    else:
        from data.generalisation import DATASETS
    names = args.datasets or list(DATASETS)
    if len(set(names)) != len(names) or set(names) - set(DATASETS):
        parser.error("Choose distinct datasets from " + ", ".join(DATASETS))
    report = run(args.data_dir, args.output_dir, {name: DATASETS[name] for name in names},
                 embedding_dir=args.embedding_dir)
    print(pd.DataFrame(report["macro"]).to_string(index=False))


if __name__ == "__main__":
    main()
