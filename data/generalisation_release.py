"""Download, unpack and verify the generalisation embeddings from Zenodo.

Each model archive stores NPY headers, unique rows and row indices.
The verifier checks the restored bytes against the pinned manifest.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from data import generalisation_vectors as vectors
from data import zenodo
from data.encoding import sha256


PIN = "generalisation-manifest.json"
DEFAULT_MANIFEST = Path(__file__).with_name(PIN)
ARCHIVE_HASHES = {
    vectors.E5: "a644d76399a1746803d1f82b36da82a9d4c50f8f08c3c1f92f664c6fab8175be",
    vectors.BLOCKER: "3a4d73cb25caaa2606326f6be93973178815564ec169ac477697ffc79f27f9c3",
    "codefuse-ai_F2LLM-v2-4B": "e13a819f0c3fcaa793a340929002a534140f8ed1ef7f3959c622749546f7ea2e",
    "codefuse-ai_F2LLM-v2-8B": "9e4952761ee0baccd85d6806182e60f050a8b0ff955b95112b31256b00d1bbcb",
    "codefuse-ai_F2LLM-v2-14B": "b3c2f24b958534e8244d33db74060d0914259044ea0ad02013d4745b6cb16d17",
}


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


def _verify(root, groups, *, allow_extra=False):
    files = [item for log, arrays in groups.values() for item in (log, *arrays)]
    expected = {item["path"] for item in files}
    found = vectors._inventory(root)
    if expected - found or (not allow_extra and found - expected):
        raise ValueError("Missing or unexpected release files")
    for item in files:
        path = root / item["path"]
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Release checksum mismatch: {path}")


def verify(run_dir, manifest=DEFAULT_MANIFEST, *, blocker_only=False):
    """Check restored arrays and logs, optionally reusing KaLM from a full release."""
    _, groups = _read_manifest(manifest)
    if blocker_only:
        groups = {vectors.BLOCKER: groups[vectors.BLOCKER]}
    _verify(Path(run_dir), groups, allow_extra=blocker_only)


def public_hashes(*, blocker_only=False):
    """Files shared by the Zenodo deposit and the public replay."""
    _, groups = _read_manifest(DEFAULT_MANIFEST)
    hashes = {PIN: sha256(DEFAULT_MANIFEST)}
    for model, (log, _) in groups.items():
        if blocker_only and model != vectors.BLOCKER:
            continue
        hashes[f"{model}.json"] = log["sha256"]
        hashes[f"{model}.npz"] = ARCHIVE_HASHES[model]
    return hashes


def download(output_dir, *, blocker_only=False):
    """Fetch the public release one file at a time, retaining verified downloads."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for name, digest in public_hashes(blocker_only=blocker_only).items():
        path = root / name
        if path.is_file() and sha256(path) == digest:
            continue
        url = zenodo.file_url(name)
        print(f"Downloading {name} from Zenodo", flush=True)
        with TemporaryDirectory(dir=root) as temp:
            part = Path(temp) / name
            zenodo.fetch(url, part)
            if sha256(part) != digest:
                raise ValueError(f"Public release checksum mismatch: {name}")
            part.replace(path)


def _pieces(item):
    return [f"{item['sha256']}_{part}.npy" for part in ("header", "values", "index")]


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


def unpack(source_dir, run_dir, manifest=DEFAULT_MANIFEST, *, blocker_only=False):
    """Restore model archives and logs to a fresh directory."""
    source = Path(source_dir)
    description, groups = _read_manifest(manifest)
    if json.loads((source / PIN).read_text()) != description:
        raise ValueError("Downloaded manifest differs from the pinned release")
    if blocker_only:
        groups = {vectors.BLOCKER: groups[vectors.BLOCKER]}
    with _fresh(run_dir) as stage:
        (stage / "evidence").mkdir()
        for model, (log, arrays) in groups.items():
            evidence = source / f"{model}.json"
            if sha256(evidence) != log["sha256"]:
                raise ValueError(f"Incorrect encoder log for {model}")
            shutil.copyfile(evidence, stage / log["path"])
            with np.load(source / f"{model}.npz", allow_pickle=False) as archive:
                expected = {p for item in arrays for p in _pieces(item)}
                if sorted(archive.zip.namelist()) != sorted(expected):
                    raise ValueError(f"Unexpected archive members for {model}")
                for item in arrays:
                    _restore_array(archive, stage / item["path"], item)
        _verify(stage, groups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help=download.__doc__)
    fetch.add_argument("--output-dir", type=Path, required=True)
    for action in (unpack, verify):
        cmd = commands.add_parser(action.__name__, help=action.__doc__)
        cmd.add_argument("--run-dir", type=Path, required=True)
        cmd.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        if action is unpack:
            cmd.add_argument("--source-dir", type=Path, required=True)
            # The README in the Zenodo deposit includes this flag.
            cmd.add_argument("--public", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command == "download":
        download(args.output_dir)
    elif args.command == "unpack":
        unpack(args.source_dir, args.run_dir, args.manifest)
    else:
        verify(args.run_dir, args.manifest)
    print(f"{args.command} complete")


if __name__ == "__main__":
    main()
