"""Install original benchmark CSVs and embeddings from a versioned Zenodo record.

The input manifest retains the historical source paths for provenance.
"""
from __future__ import annotations

import json
from pathlib import Path

from data import zenodo
from exp import config
from exp.protocol import MODELS, select_cells

MANIFEST = Path(__file__).with_name("input-manifest.json")


def _manifest():
    return json.loads(MANIFEST.read_text())


def _selected(manifest, datasets=None, models=None, scope="all", kind="all"):
    if kind not in ("raw", "records", "attributes", "all"):
        raise ValueError("kind must be raw, records, attributes or all")
    selected_datasets = {cell[0] for cell in select_cells(scope, datasets)}
    selected_models = set(MODELS if models is None else models)
    if not selected_models or selected_models - set(MODELS):
        raise ValueError("models must select frozen model stems")
    records = selected_models | {config.MODEL}
    return [item for item in manifest["files"]
            if item["dataset"] in selected_datasets
            and (kind == "all" or item["kind"] == kind)
            and (item["kind"] == "raw" or
                 item["model"] in (records if item["kind"] == "records" else selected_models))]


def _check_file(path, item):
    from data.prepare import sha256_file
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run bash scripts/download.sh first.")
    if path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
        raise ValueError("Input checksum mismatch: " + str(path))


def download_data(datasets=None, models=None, scope="all", kind="all", data_root=None):
    """Download only requested inputs; complete existing inputs are hash-checked."""
    manifest = _manifest()
    root = Path(data_root or config.BENCH_DIR)
    items = _selected(manifest, datasets, models, scope, kind)
    missing = set()
    for item in items:
        path = root / item["path"]
        if path.exists():
            _check_file(path, item)
        else:
            missing.add(item["path"])
    groups = zenodo.original_archives(manifest["files"])
    pending = {name: entries for name, entries in groups.items()
               if any(item["path"] in missing for item in entries)}
    size = sum(item["bytes"] for entries in pending.values() for item in entries)
    print(f"{len(items)} inputs, {len(pending)} Zenodo archives to fetch "
          f"({size / 1e9:.2f} GB before ZIP headers)", flush=True)
    for name, entries in pending.items():
        zenodo.install_archive(name, entries, root, missing)
    return {"files": len(items), "data_root": str(root), "verified": True}


def verify_data(datasets=None, models=None, scope="all", kind="all", data_root=None,
                verify_embeddings=True):
    """Verify hashes and vector/table alignment; evaluation labels are checked only here."""
    import numpy as np
    import pandas as pd
    manifest = _manifest()
    root = Path(data_root or config.BENCH_DIR)
    items = _selected(manifest, datasets, models, scope, kind if verify_embeddings else "raw")
    table_rows = {}
    for item in items:
        path = root / item["path"]
        _check_file(path, item)
        if item["kind"] == "raw":
            frame = pd.read_csv(path, dtype=str)
            if path.name in ("left.csv", "right.csv"):
                if frame["id"].isna().any() or frame["id"].duplicated().any():
                    raise ValueError("Table IDs must be nonmissing and unique: " + str(path))
                table_rows[item["dataset"], path.stem] = len(frame)
            continue
        vectors = np.load(path, mmap_mode="r", allow_pickle=False)
        side = path.stem.rsplit("_", 1)[1]
        key = item["dataset"], side
        if key not in table_rows:
            table_rows[key] = len(pd.read_csv(root / item["dataset"] / (side + ".csv"), usecols=["id"]))
        if (list(vectors.shape) != item["shape"] or str(vectors.dtype) != item["dtype"]
                or len(vectors) != table_rows[key]):
            raise ValueError("Embedding shape, dtype or table row count mismatch: " + str(path))
    print("Verified {} public input files".format(len(items)), flush=True)
    return {"files": len(items), "data_root": str(root), "verified": True}
