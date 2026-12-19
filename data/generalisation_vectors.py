"""Verify the Kaggle generalisation notebook outputs against the prepared catalogs.

The run directory contains evidence/ and embeddings/. Use --models to check
completed models while other groups are running. Only a full run can produce
a release manifest. Ground truth is unnecessary for vector verification.
With --expand, copy notebook outputs and reconstruct decoder field vectors
in the run directory, keeping the original archive intact.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data.encoding import LLM_MODELS, PLM_MODELS, attribute_column, dataframe_to_text, scatter, sha256
from data.generalisation import MANIFEST
from exp.config import MODEL as BLOCKER


E5 = "e5_large_v2"
E5_REVISION = "f169b11e22de13617baa190a028a32f3493550b6"
DIMENSIONS = {
    E5: 1024, BLOCKER: 3840,
    "codefuse-ai_F2LLM-v2-4B": 2560, "codefuse-ai_F2LLM-v2-8B": 4096,
    "codefuse-ai_F2LLM-v2-14B": 5120,
}
SCHEMA = "zeroerpp-generalisation-vectors-v1"


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _metadata(report, model):
    gpu, encoder = report["gpu"], report["encoder"]
    packages = ["torch", "transformers", "numpy", "pandas", "accelerate"]
    if model == E5:
        packages.append("sentence-transformers")
        repository, prefix = PLM_MODELS[E5]
        expected = dict(repository=repository, checkpoint=repository, prefix=prefix,
                        pooling="checkpoint-native", devices=["cuda:0"],
                        requested_revision=E5_REVISION)
        if encoder.get("resolved_revision") not in (None, E5_REVISION):
            raise ValueError(f"{model}: unexpected checkpoint revision")
    else:
        repository = LLM_MODELS[model]
        slug = repository.split("/")[1].lower().replace(".", "-")
        expected = dict(repository=repository, prefix="", pooling="last-token",
                        dtype="bfloat16", device_map="auto")
        files = report["checkpoint_files"]
        if (not gpu or "RTX PRO 6000" not in gpu[0].upper()
                or encoder["padding_side"] not in ("left", "right")
                or slug not in Path(encoder["checkpoint"]).parts or "config.json" not in files
                or not any(name.endswith(".safetensors") for name in files)
                or any(not re.fullmatch("[a-f0-9]{64}", item["sha256"])
                       or type(item["bytes"]) is not int or item["bytes"] <= 0
                       for item in files.values())):
            raise ValueError(f"{model}: invalid decoder GPU or checkpoint provenance")
    expected.update(dimension=DIMENSIONS[model], gpu_names=gpu, max_length=512)
    versions = [report["python"], report["cuda"], *(report["packages"][p] for p in packages)]
    if (report["complete"] is not True or report["model"] != model
            or not isinstance(gpu, list) or not gpu or not _positive(report["load_seconds"])
            or not all(isinstance(s, str) and s.strip() for s in gpu + versions)
            or any(encoder.get(key) != value for key, value in expected.items())):
        raise ValueError(f"{model}: incomplete run or incorrect encoder/device")


def _tables(data_dir):
    """Recompute the notebook's ordered text hashes and field masks once."""
    for dataset, spec in MANIFEST["datasets"].items():
        for side in ("left", "right"):
            source = data_dir / dataset / f"{side}.csv"
            digest = sha256(source)
            if digest != spec[side]["prepared_sha256"]:
                raise ValueError(f"Source checksum mismatch: {source}")
            frame = pd.read_csv(source)
            if len(frame) != spec[side]["rows"] or list(frame) != ["id", *spec["attributes"]]:
                raise ValueError(f"Unexpected source schema or size: {source}")
            for field in [None, *spec["attributes"]]:
                if field:
                    texts, inverse, present = attribute_column(frame, field)
                else:
                    texts = dataframe_to_text(frame, spec["attributes"])
                    inverse, present = None, np.ones(len(frame), dtype=bool)
                text_digest = hashlib.sha256(json.dumps(texts).encode()).hexdigest()
                yield ((dataset, side, field), (digest, text_digest, len(texts), present, inverse))


def _matrix(path, shape, present, inverse):
    """Bound memory by checking rows in blocks, even for the 14B encoder."""
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if (matrix.shape != shape or matrix.dtype != np.float32
            or matrix.offset + matrix.nbytes != path.stat().st_size):
        raise ValueError(f"Invalid matrix shape, dtype or size: {path}")
    if inverse is not None:
        # The notebook encodes each distinct present field value once.
        rows = np.flatnonzero(present)
        first = rows[np.unique(inverse, return_index=True)[1]][inverse]
        repeat = first != rows
        rows, first = rows[repeat], first[repeat]
        for i in range(0, len(rows), 1024):
            if not np.array_equal(matrix[rows[i:i+1024]], matrix[first[i:i+1024]]):
                raise ValueError(f"Repeated field values have different vectors: {path}")
    for i in range(0, len(matrix), 1024):
        x, observed = matrix[i:i+1024], present[i:i+1024]
        if (not np.isfinite(x).all() or x[~observed].any()
                or not np.allclose(np.linalg.norm(x, axis=1)[observed], 1., atol=1e-4)):
            raise ValueError(f"Invalid vector norm, missing row or nonfinite value: {path}")


def _measurements(report, expected):
    model = report["model"]
    for row in report["measurements"]:
        key = row["dataset"], row["side"], row["field"]
        n = expected.pop(key, None)
        batch = (256 if row["field"] else 128) if model == E5 else (64 if row["field"] else 32)
        # E5 worker processes can allocate all GPU memory outside the parent.
        peak = row["peak_memory_bytes"]
        if (n is None or row["texts"] != n or row["repeat"] != 1
                or row["kind"] != ("attribute" if row["field"] else "record")
                or row["batch_size"] != batch or type(peak) is not int or peak < 0
                or (model != E5 and not peak) or not _positive(row["seconds"])
                or not math.isclose(n / row["seconds"], row["texts_per_second"], rel_tol=1e-10)):
            raise ValueError(f"{model}: unexpected or invalid timing for {key}")
    if expected:
        raise ValueError(f"{model}: missing measurements for {list(expected)}")


def _paths(model, tables):
    """Derive paths from the protocol, never from notebook output JSON."""
    for dataset, side, field in tables:
        if field and model == BLOCKER:
            continue
        kind = "attribute" if field else "record"
        stem = model + ("_" + field if field else "")
        relative = f"embeddings/{kind}/{dataset}/{stem}_{side}.npy"
        yield relative, (dataset, side, field)


def _files(run_dir, model, tables):
    log = f"evidence/{model}.json"
    report = json.loads((run_dir / log).read_text())
    _metadata(report, model)
    yield dict(path=log, sha256=sha256(run_dir / log), bytes=(run_dir / log).stat().st_size)
    cached, measured = {}, {}
    outputs = report["outputs"]
    for relative, key in _paths(model, tables):
        dataset, side, field = key
        source, text, n, present, inverse = tables[key]
        path = run_dir / relative
        item = outputs.pop(relative, None)
        if not item or not path.is_file():
            raise ValueError(f"Missing array or notebook evidence: {relative}")
        shape = (len(present), DIMENSIONS[model])
        previous = cached.get((field, text))
        reused = f"{model}-{text}.npy" if previous else None
        if not previous:
            measured[dataset, side, field] = n
        details = dict(shape=list(shape), dtype="float32", bytes=path.stat().st_size,
                       input_sha256=source, text_sha256=text, reused=reused)
        if not _positive(item["save_seconds"]) or any(item[k] != v for k, v in details.items()):
            raise ValueError(f"Invalid notebook evidence: {relative}")
        digest = sha256(path)
        if item["sha256"] != digest:
            raise ValueError(f"Vector checksum mismatch: {relative}")
        if previous:
            old_digest, old_present, old_inverse = previous
            if (np.array_equal(old_present, present) and np.array_equal(old_inverse, inverse)
                    and digest != old_digest):
                raise ValueError(f"Reused field changed: {relative}")
        elif field and dataset in ("D5", "D6", "D7"):
            cached[field, text] = (digest, present, inverse)
        _matrix(path, shape, present, inverse)
        yield dict(path=relative, sha256=digest, bytes=details["bytes"],
                   shape=list(shape), dtype="float32")
    if outputs:
        raise ValueError(f"{model}: unexpected outputs {list(outputs)}")
    _measurements(report, measured)


def _inventory(root):
    if root.is_symlink():
        raise ValueError(f"Unexpected symlink: {root}")
    files = set()
    for name in ("embeddings", "evidence"):
        folder = root / name
        if folder.is_symlink():
            raise ValueError(f"Unexpected symlink: {folder}")
        for path in folder.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"Unexpected symlink: {path}")
            if path.is_file():
                files.add(path.relative_to(root).as_posix())
            elif not path.is_dir():
                raise ValueError(f"Unexpected file type: {path}")
    return files


def _restore(path, target, table, width):
    _, _, n, present, inverse = table
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != ["inverse", "present", "vectors"]:
            raise ValueError(f"Invalid archive members: {path}")
        mask, indices, vectors = archive["present"], archive["inverse"], archive["vectors"]
        if (vectors.dtype != np.float32 or vectors.shape != (n, width)
                or mask.dtype != np.bool_ or indices.dtype.kind not in "iu"
                or not np.array_equal(mask, present) or not np.array_equal(indices, inverse)):
            raise ValueError(f"Invalid field archive or row mapping: {path}")
        np.save(target, scatter(vectors, inverse, present, len(mask)), allow_pickle=False)


def _stage(source, stage, models, tables):
    """Stage selected models and allow E5 and RTX outputs to arrive separately."""
    files = _inventory(source)
    available = {model for model in DIMENSIONS if f"evidence/{model}.json" in files}
    selected = available.intersection(models)
    if not selected:
        raise ValueError("No requested model evidence in the notebook output")
    for model in available:
        log = f"evidence/{model}.json"
        files.remove(log)
        if model in selected:
            report = json.loads((source / log).read_text())
            _metadata(report, model)
            if set(report["outputs"]) != {path for path, _ in _paths(model, tables)}:
                raise ValueError(f"Unexpected notebook output names: {log}")
            (stage / log).parent.mkdir(exist_ok=True)
            copyfile(source / log, stage / log)
        for relative, key in _paths(model, tables):
            packed = model != E5 and key[2] is not None
            name = relative.removesuffix(".npy") + ".npz" if packed else relative
            files.discard(name)
            if model in selected:
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if packed:
                    _restore(source / name, target, tables[key], DIMENSIONS[model])
                else:
                    copyfile(source / name, target)
    if files:
        raise ValueError(f"Unexpected notebook files: {sorted(files)}")
    return selected


def run(run_dir, data_dir, models=None, create_manifest=None, verify_manifest=None, expand=None):
    """Verify every requested model. Release manifests cover all five models."""
    root = Path(run_dir)
    models = list(DIMENSIONS if models is None else models)
    if not models or len(set(models)) != len(models) or set(models) - DIMENSIONS.keys():
        raise ValueError("Select distinct generalisation models")
    full = set(models) == DIMENSIONS.keys()
    if create_manifest and verify_manifest:
        raise ValueError("Select only one manifest action")
    if (create_manifest or verify_manifest) and not full:
        raise ValueError("Release manifests require all models")
    if create_manifest and Path(create_manifest).exists():
        raise FileExistsError(create_manifest)
    tables = dict(_tables(Path(data_dir)))
    found = _inventory(root)
    if expand:
        if root.resolve() == Path(expand).resolve():
            raise ValueError("Expansion requires a separate run directory")
        root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) if expand else nullcontext() as temp:
        staged = _stage(Path(expand), Path(temp), models, tables) if expand else set()
        files = [entry for model in models
                 for entry in _files(Path(temp) if model in staged else root, model, tables)]
        files.sort(key=lambda item: item["path"])
        unexpected = found - {entry["path"] for entry in files}
        if full and unexpected:
            raise ValueError(f"Unexpected release files: {sorted(unexpected)}")
        manifest = dict(schema=SCHEMA, files=files)
        if verify_manifest and json.loads(Path(verify_manifest).read_text()) != manifest:
            raise ValueError("Release manifest mismatch")
        if staged:
            # Validate every conflict before publishing any file. Hard links
            # from our own staging tree fail if a destination already exists.
            for entry in files:
                rel = entry["path"]
                if rel in found and (Path(temp) / rel).exists() and sha256(root / rel) != entry["sha256"]:
                    raise FileExistsError(f"Existing output differs: {rel}")
            for entry in files:
                rel = entry["path"]
                if rel not in found:
                    (root / rel).parent.mkdir(parents=True, exist_ok=True)
                    (root / rel).hardlink_to(Path(temp) / rel)
    if create_manifest:
        with TemporaryDirectory(dir=Path(create_manifest).parent) as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            Path(create_manifest).hardlink_to(path)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--expand", type=Path, help="Kaggle output directory containing field archives")
    parser.add_argument("--models", nargs="+", choices=list(DIMENSIONS))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--create-manifest", type=Path)
    action.add_argument("--verify-manifest", type=Path)
    files = run(**vars(parser.parse_args()))["files"]
    print(f"Verified {sum('shape' in item for item in files)} arrays and "
          f"{sum('shape' not in item for item in files)} evidence files.")
