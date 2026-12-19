"""Verify supplementary Kaggle record timings against the released vectors.

Run with python -m utils.record_timings --run-dir RUN --data-dir DATA --output-dir REPORT.
RUN contains evidence/ and embeddings/record/. DATA contains the original
embeddings/record/ tree. Neither tree nor the historical timings are modified.
Use --evidence-only to recompute the medians from the archived notebook logs.
"""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

import numpy as np
import pandas as pd

from data.benchmarks import DATASETS
from data.download import MANIFEST, download_data
from data.encoding import LLM_MODELS, sha256


SIDES = ("left", "right")
DEPTHS = (1, 5, 10, 100)


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def _metadata(report, model):
    gpu, encoder = report["gpu"], report["encoder"]
    expected = dict(repository=LLM_MODELS[model], prefix="", max_length=512, pooling="last-token",
                    dtype="bfloat16", device_map="auto", gpu_names=gpu)
    if (report["complete"] is not True or report["model"] != model
            or not isinstance(gpu, list) or not gpu or not all(isinstance(s, str) and s for s in gpu)
            or "RTX PRO 6000" not in gpu[0].upper()
            or any(encoder.get(key) != value for key, value in expected.items())
            or encoder["padding_side"] not in SIDES or not encoder["checkpoint"]
            or not _positive(report["load_seconds"])):
        raise ValueError(f"{model}: incomplete run or incorrect encoder/device")
    versions = [report["python"], report["cuda"]]
    versions.extend(report["packages"][p] for p in ("torch", "transformers", "numpy", "pandas", "accelerate"))
    files = report["checkpoint_files"]
    if (not all(isinstance(v, str) and v.strip() for v in versions) or "config.json" not in files
            or not any(name.endswith(".safetensors") for name in files)
            or any(not _digest(item["sha256"]) or not _positive(item["bytes"]) for item in files.values())):
        raise ValueError(f"{model}: incomplete software or checkpoint provenance")


def _measurements(report, tables):
    """Only three distinct full-table calls per side satisfy the notebook protocol."""
    model = report["model"]
    remaining = {(dataset, side, rep) for dataset, side in tables for rep in (1, 2, 3)}
    for row in report["measurements"]:
        key = row["dataset"], row["side"], row["repeat"]
        if type(row["repeat"]) is not int or key not in remaining:
            raise ValueError(f"{model}: duplicate or unexpected timing {key}")
        remaining.remove(key)
        n = tables[key[:2]]["shape"][0]
        if (row["kind"] != "record" or row["field"] is not None
                or any(type(row[k]) is not int for k in ("texts", "batch_size", "peak_memory_bytes"))
                or row["texts"] != n or row["batch_size"] != 32
                or not all(_positive(row[k]) for k in ("seconds", "texts_per_second", "peak_memory_bytes"))
                or not math.isclose(n / row["seconds"], row["texts_per_second"], rel_tol=1e-10)):
            raise ValueError(f"{model}: invalid timing {key}")
        yield dict(row, model=model, gpu=report["gpu"][0])
    if remaining:
        raise ValueError(f"{model}: missing timings {sorted(remaining)}")


def _vectors(root, reference, digest):
    path = root / reference["path"]
    if path.stat().st_size != reference["bytes"] or sha256(path) != digest:
        raise ValueError(f"Size or SHA-256 mismatch for {path}")
    vectors = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(vectors.shape) != reference["shape"] or str(vectors.dtype) != reference["dtype"]:
        raise ValueError(f"Incorrect shape or dtype for {path}")
    return vectors


def _cosine_drift(original, fresh):
    # Normalize in float64 to resolve small changes without materializing the full matrix.
    distances = []
    for start in range(0, len(original), 1024):
        x, y = (v[start:start + 1024].astype(np.float64) for v in (original, fresh))
        for matrix in (x, y):
            norms = np.linalg.norm(matrix, axis=1)
            if not np.allclose(norms, 1., atol=1e-4):
                raise ValueError("Non-unit or nonfinite record vectors")
            matrix /= norms[:, None]
        # Half the squared distance between unit vectors equals 1 - cosine.
        distances.append(.5 * np.square(x - y).sum(axis=1))
    values = np.concatenate(distances)
    return dict(mean_cosine_drift=float(values.mean()), max_cosine_drift=float(values.max()))


def _agreement(vectors, identical):
    """Compare prefixes from one depth-100 search per direction and vector set."""
    if not identical:
        from exp.blocking import nn_search

    for side, other in (("left", "right"), ("right", "left")):
        n = len(vectors[side][0])
        if not identical:
            original, fresh = (nn_search(index, query, max(DEPTHS), "cosine")
                               for index, query in zip(vectors[other], vectors[side]))
        for k in DEPTHS:
            ordered, common = n, n * k
            if not identical:
                a, b = original[:, :k], fresh[:, :k]
                ordered = int((a == b).all(axis=1).sum())
                # Each side has unique neighbors, so duplicates are exactly the intersection.
                merged = np.concatenate((a, b), axis=1)
                merged.sort(axis=1)
                common = int((merged[:, 1:] == merged[:, :-1]).sum())
            yield dict(query_side=side, k=k, queries=n, identical_inputs=identical, identical_ordered_lists=ordered,
                       ordered_agreement=ordered / n, common_neighbors=common, overlap=common / (n * k))


def _reports(run_dir, inputs):
    for model in LLM_MODELS:
        log = run_dir / "evidence" / (model + ".json")
        report = json.loads(log.read_text())
        _metadata(report, model)
        refs = {(d, s): inputs[f"embeddings/record/{d}/{model}_{s}.npy"] for d in DATASETS for s in SIDES}
        if set(report["outputs"]) != {item["path"] for item in refs.values()}:
            raise ValueError(f"{model}: unexpected or missing record outputs")
        yield model, log, report, refs, list(_measurements(report, refs))


def medians(run_dir):
    """Rebuild the time table without loading either set of vectors."""
    inputs = {item["path"]: item for item in json.loads(MANIFEST.read_text())["files"]}
    calls = [row for *_, measurements in _reports(Path(run_dir), inputs) for row in measurements]
    sides = pd.DataFrame(calls).groupby(["model", "dataset", "side"]).seconds.median()
    table = sides.groupby(["model", "dataset"]).sum().unstack()
    table["total"] = table.sum(axis=1)
    return table


def run(run_dir, data_dir, output_dir):
    run_dir, data_dir, output_dir = map(Path, (run_dir, data_dir, output_dir))
    manifest = json.loads(MANIFEST.read_text())
    inputs = {item["path"]: item for item in manifest["files"]}
    calls, tables, neighbors, text_hashes, provenance = [], [], [], {}, {}
    for model, log, report, refs, measurements in _reports(run_dir, inputs):
        calls.extend(measurements)
        provenance[model] = {k: v for k, v in report.items() if k not in ("measurements", "outputs")}
        provenance[model]["evidence_sha256"] = sha256(log)
        for dataset in DATASETS:
            vectors, identical = {}, True
            for side in SIDES:
                ref = refs[dataset, side]
                item = report["outputs"][ref["path"]]
                if (item["reused"] is not None or not _positive(item["save_seconds"])
                        or any(item[k] != ref[k] for k in ("bytes", "shape", "dtype"))
                        or report["encoder"]["dimension"] != ref["shape"][1]
                        or item["input_sha256"] != inputs[f"{dataset}/{side}.csv"]["sha256"]
                        or not _digest(item["text_sha256"])
                        or text_hashes.setdefault((dataset, side), item["text_sha256"]) != item["text_sha256"]):
                    raise ValueError(f"Wrong source, reused vectors or invalid metadata for {ref['path']}")
                vectors[side] = (_vectors(data_dir, ref, ref["sha256"]), _vectors(run_dir, ref, item["sha256"]))
                exact = item["sha256"] == ref["sha256"]
                identical &= exact
                seconds = [r["seconds"] for r in measurements if (r["dataset"], r["side"]) == (dataset, side)]
                tables.append(dict(model=model, dataset=dataset, side=side, texts=ref["shape"][0],
                                   median_seconds=median(seconds), min_seconds=min(seconds), max_seconds=max(seconds),
                                   original_sha256=ref["sha256"], generated_sha256=item["sha256"], identical=exact,
                                   input_sha256=item["input_sha256"], text_sha256=item["text_sha256"],
                                   **_cosine_drift(*vectors[side])))
            neighbors.extend(dict(model=model, dataset=dataset, **row) for row in _agreement(vectors, identical))

    frame = pd.DataFrame(tables)
    totals = frame.groupby("model", as_index=False).agg(
        texts=("texts", "sum"), seconds=("median_seconds", "sum"), identical_files=("identical", "sum"),
        max_cosine_drift=("max_cosine_drift", "max"))
    agreement = pd.DataFrame(neighbors).groupby("k", as_index=False).agg(
        min_overlap=("overlap", "min"), min_ordered_agreement=("ordered_agreement", "min"))
    summary = dict(schema="zeroerpp-supplementary-record-timings-v1", historical_measurement=False,
                   aggregation="Sum of three-run medians per table, excluding load, warm-up and save",
                   manifest_sha256=sha256(MANIFEST), reference=manifest["embeddings_source"],
                   measurements=len(calls), arrays=len(tables), identical_files=int(frame.identical.sum()),
                   totals=totals.to_dict("records"), neighbor_agreement=agreement.to_dict("records"),
                   provenance=provenance)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("measurements", calls), ("tables", frame), ("neighbors", neighbors), ("totals", totals)):
        pd.DataFrame(rows).to_csv(output_dir / (name + ".csv"), index=False)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evidence-only", action="store_true")
    mode.add_argument("--download-original", action="store_true",
                      help="Fetch or check only the 100 published decoder record arrays")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.evidence_only:
        print(medians(args.run_dir or Path("verification/record-timings")).round(3).to_string())
    else:
        if not (args.run_dir and args.data_dir and args.output_dir):
            parser.error("Vector verification needs --run-dir, --data-dir and --output-dir")
        if args.download_original:
            download_data(models=list(LLM_MODELS), kind="records", data_root=args.data_dir)
        result = run(args.run_dir, args.data_dir, args.output_dir)
        print(f"{result['measurements']} measurements, {result['identical_files']}/{result['arrays']} identical files")
