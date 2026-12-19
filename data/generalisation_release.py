"""Pack, restore and verify the generalisation embeddings.

Use --public for the complete dataset with five model archives, five logs
and the manifest. The original private dataset links to the F2LLM notebook
outputs. Each stored array uses its original NPY header, unique rows and a
row index. The verifier checks the restored bytes against the manifest.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from data import generalisation_vectors as vectors
from data.encoding import sha256
from data.generalisation import prepare


ARCHIVED = {vectors.E5, vectors.BLOCKER}
SOURCE = "f2llm-source.json"
PIN = "generalisation-manifest.json"
DEFAULT_MANIFEST = Path(__file__).with_name(PIN)
DEFAULT_TABLES = Path("data/generalisation-inputs/tables")
PUBLIC_URL = ("https://www.kaggle.com/api/v1/datasets/download/"
              "michaildarm/zeroerpp-generalisation-embeddings/{}?datasetVersionNumber=1")
ARCHIVE_HASHES = {
    vectors.E5: "a644d76399a1746803d1f82b36da82a9d4c50f8f08c3c1f92f664c6fab8175be",
    vectors.BLOCKER: "3a4d73cb25caaa2606326f6be93973178815564ec169ac477697ffc79f27f9c3",
    "codefuse-ai_F2LLM-v2-4B": "e13a819f0c3fcaa793a340929002a534140f8ed1ef7f3959c622749546f7ea2e",
    "codefuse-ai_F2LLM-v2-8B": "9e4952761ee0baccd85d6806182e60f050a8b0ff955b95112b31256b00d1bbcb",
    "codefuse-ai_F2LLM-v2-14B": "b3c2f24b958534e8244d33db74060d0914259044ea0ad02013d4745b6cb16d17",
}


def _linked_models(groups, public):
    return set() if public else groups.keys() - ARCHIVED


def _notebook_source(linked):
    return dict(kernel="michaildarm/zeroerpp-generalisation-rtx/3",
                file_pattern="codefuse-ai_F2LLM-v2-", models=sorted(linked))


def _read_manifest(path):
    """Only paths derived from the fixed benchmark may enter or leave a bundle."""
    manifest = json.loads(Path(path).read_text())
    entries = {item["path"]: item for item in manifest["files"]}
    tables = [(dataset, side, field) for dataset, spec in vectors.MANIFEST["datasets"].items()
              for side in ("left", "right") for field in [None, *spec["attributes"]]]
    groups = {}
    for model, width in vectors.DIMENSIONS.items():
        arrays = []
        for name, (dataset, side, _) in vectors._paths(model, tables):
            item = entries.pop(name, {})
            rows = vectors.MANIFEST["datasets"][dataset][side]["rows"]
            if item.get("shape") != [rows, width] or item.get("dtype") != "float32":
                raise ValueError(f"Missing or invalid release array: {name}")
            arrays.append(item)
        log = f"evidence/{model}.json"
        if log not in entries:
            raise ValueError(f"Missing release evidence: {log}")
        groups[model] = (entries.pop(log), arrays)
    if (manifest["schema"] != vectors.SCHEMA or entries
            or len(manifest["files"]) != sum(len(a) + 1 for _, a in groups.values())
            or any(not re.fullmatch("[0-9a-f]{64}", item["sha256"])
                   or type(item["bytes"]) is not int or item["bytes"] <= 0
                   for item in manifest["files"])):
        raise ValueError("Invalid generalisation manifest")
    return manifest, groups


@contextmanager
def _fresh(directory):
    path = Path(directory)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / "stage"
        stage.mkdir()
        yield stage
        stage.rename(path)


def _verify(root, manifest):
    if vectors._inventory(root) != {item["path"] for item in manifest["files"]}:
        raise ValueError("Missing or unexpected release files")
    for item in manifest["files"]:
        path = root / item["path"]
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Release checksum mismatch: {path}")


def verify(run_dir, manifest=DEFAULT_MANIFEST):
    _verify(Path(run_dir), _read_manifest(manifest)[0])


def download(output_dir):
    """Fetch the public release one file at a time, retaining verified downloads."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    _, groups = _read_manifest(DEFAULT_MANIFEST)
    hashes = {PIN: sha256(DEFAULT_MANIFEST)}
    for model, (log, _) in groups.items():
        hashes[f"{model}.json"] = log["sha256"]
        hashes[f"{model}.npz"] = ARCHIVE_HASHES[model]
    for name, digest in hashes.items():
        path = root / name
        if path.is_file() and sha256(path) == digest:
            continue
        print(f"Downloading {name}", flush=True)
        with TemporaryDirectory(dir=root) as temp:
            part = Path(temp) / name
            with urlopen(PUBLIC_URL.format(name), timeout=120) as src, part.open("wb") as dest:
                shutil.copyfileobj(src, dest, length=8 * 1024 * 1024)
            if sha256(part) != digest:
                raise ValueError(f"Public release checksum mismatch: {name}")
            part.replace(path)


def _pieces(item):
    return [f"{item['sha256']}_{part}.npy" for part in ("header", "values", "index")]


def _pack_array(archive, path, item):
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if (matrix.dtype != np.float32 or list(matrix.shape) != item["shape"]
            or matrix.offset + matrix.nbytes != item["bytes"]):
        raise ValueError(f"Unexpected NPY layout: {path}")
    header = np.fromfile(path, dtype=np.uint8, count=matrix.offset)
    # Process the bytes in storage order, preserving even Fortran-order
    # inputs and distinct float bit patterns. Never round or requantise.
    rows = matrix.ravel(order="K").reshape(matrix.shape)
    seen, keep = {}, []
    index = np.empty(len(rows), dtype=np.int32)
    for i, row in enumerate(rows):
        code = seen.setdefault(row.tobytes(), len(seen))
        if code == len(keep):
            keep.append(i)
        index[i] = code
    del seen
    for name, array in zip(_pieces(item), (header, rows[keep], index)):
        with archive.open(name, "w") as stream:
            np.save(stream, array, allow_pickle=False)


def pack(run_dir, output_dir, manifest=DEFAULT_MANIFEST, *, public=False):
    """Stage a Kaggle dataset from verified embeddings and encoder logs."""
    root = Path(run_dir)
    description, groups = _read_manifest(manifest)
    linked = _linked_models(groups, public)
    with _fresh(output_dir) as stage:
        _verify(root, description)
        shutil.copyfile(manifest, stage / PIN)
        if linked:
            (stage / SOURCE).write_text(json.dumps(_notebook_source(linked), indent=2) + "\n")
        for model, (log, arrays) in groups.items():
            shutil.copyfile(root / log["path"], stage / f"{model}.json")
            if model in linked:
                continue
            with ZipFile(stage / f"{model}.npz", "x", ZIP_DEFLATED, compresslevel=5) as archive:
                for item in {a["sha256"]: a for a in arrays}.values():
                    _pack_array(archive, root / item["path"], item)


def _restore_array(archive, target, item):
    count, width = item["shape"]
    header, values, index = (archive[name] for name in _pieces(item))
    if (header.dtype != np.uint8 or header.shape != (item["bytes"] - 4 * count * width,)
            or values.dtype != np.float32 or values.ndim != 2 or values.shape[1] != width
            or not 1 <= len(values) <= count or index.dtype != np.int32 or index.shape != (count,)
            or index.min() < 0 or index.max() >= len(values)):
        raise ValueError(f"Invalid packed matrix: {item['path']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(header)
        for start in range(0, count, 1024):
            stream.write(values[index[start:start + 1024]])


def unpack(source_dir, run_dir, manifest=DEFAULT_MANIFEST, *, public=False,
           decoder_dir=None, data_dir=DEFAULT_TABLES):
    """Restore a downloaded or mounted flat dataset to a fresh directory."""
    source = Path(source_dir)
    description, groups = _read_manifest(manifest)
    if json.loads((source / PIN).read_text()) != description:
        raise ValueError("Kaggle manifest differs from the pinned release")
    linked = _linked_models(groups, public)
    if linked:
        if json.loads((source / SOURCE).read_text()) != _notebook_source(linked):
            raise ValueError("Unexpected F2LLM notebook source")
        if not decoder_dir:
            raise ValueError("Supply the F2LLM notebook output with --decoder-dir")
    with _fresh(run_dir) as stage:
        (stage / "evidence").mkdir()
        for model, (log, arrays) in groups.items():
            evidence = source / f"{model}.json"
            if sha256(evidence) != log["sha256"]:
                raise ValueError(f"Incorrect encoder log for {model}")
            if model in linked:
                continue
            shutil.copyfile(evidence, stage / log["path"])
            with np.load(source / f"{model}.npz", allow_pickle=False) as archive:
                expected = {p for item in arrays for p in _pieces(item)}
                if sorted(archive.zip.namelist()) != sorted(expected):
                    raise ValueError(f"Unexpected archive members for {model}")
                for item in arrays:
                    _restore_array(archive, stage / item["path"], item)
        if linked:
            if not Path(data_dir).exists():
                prepare(None, data_dir)
            vectors.run(stage, data_dir, expand=decoder_dir, verify_manifest=manifest)
        else:
            _verify(stage, description)


def restore(archive, run_dir, manifest=DEFAULT_MANIFEST, *, public=False,
            decoder_dir=None, data_dir=DEFAULT_TABLES):
    """Restore a Kaggle dataset ZIP, including the checks used for a mounted dataset."""
    root = Path(run_dir)
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    _, groups = _read_manifest(manifest)
    linked = _linked_models(groups, public)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as temp:
        # Never pass downloaded paths to extractall. Only the expected
        # model archives, logs and manifest are written to the staging area.
        with ZipFile(archive) as bundle:
            names = {f"{m}.json" for m in groups} | {f"{m}.npz" for m in groups if m not in linked} | {PIN}
            if linked:
                names.add(SOURCE)
            if sorted(bundle.namelist()) != sorted(names):
                raise ValueError("Unexpected Kaggle dataset filenames")
            for name in names:
                with bundle.open(name) as src, (Path(temp) / name).open("xb") as dest:
                    shutil.copyfileobj(src, dest, length=8 * 1024 * 1024)
        unpack(temp, root, manifest, public=public, decoder_dir=decoder_dir, data_dir=data_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    fetch = commands.add_parser("download", help=download.__doc__)
    fetch.add_argument("--output-dir", type=Path, required=True)
    fetch.set_defaults(action=download)
    for action in (pack, unpack, verify, restore):
        cmd = commands.add_parser(action.__name__, help=action.__doc__)
        cmd.add_argument("--run-dir", type=Path, required=True)
        cmd.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        if action is pack:
            cmd.add_argument("--output-dir", type=Path, required=True)
        if action is unpack:
            cmd.add_argument("--source-dir", type=Path, required=True)
        if action is restore:
            cmd.add_argument("--archive", type=Path, required=True)
        if action in (pack, unpack, restore):
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument("--public", action="store_true", help="Use the complete five-model dataset")
        if action in (unpack, restore):
            mode.add_argument("--decoder-dir", type=Path)
            cmd.add_argument("--data-dir", type=Path, default=DEFAULT_TABLES)
        cmd.set_defaults(action=action)
    options = vars(parser.parse_args())
    action = options.pop("action")
    action(**options)
    print(f"{action.__name__} complete")
