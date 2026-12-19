"""Prepare the five additional pyJedAI catalog pairs for ZeroER++.

Use the original pipe-delimited tables. Preserve row order, including rows
with no shared fields. The manifest maps attributes by position, using the
last component of each source URI. Only D5 and D6 reduce dates to years.
IDs stay outside the attributes and links are exported separately.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen


MANIFEST = json.loads(Path(__file__).with_name("generalisation-inputs.json").read_text())
DATASETS = {name: {"attributes": spec["attributes"]}
            for name, spec in MANIFEST["datasets"].items()}


def _check(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {path}")


def _convert(source, target, table, attributes, endpoints=None):
    """Convert one pinned table. Ground truth can only check existing IDs."""
    _check(source, table["sha256"])
    keys = set()
    with source.open(encoding="utf-8-sig", newline="") as src, \
            target.open("w", encoding="utf-8", newline="") as dst:
        reader = csv.reader(src, delimiter="|", strict=True)
        header = [name.rsplit("/", 1)[-1] for name in next(reader)]
        if len(set(header)) != len(header):
            raise ValueError(f"Ambiguous source columns: {source}")
        writer = csv.writer(dst, lineterminator="\n")
        columns = table["columns"]
        if endpoints is None:
            if "id" in columns or len(columns) != len(attributes):
                raise ValueError(f"Invalid field mapping: {source}")
            writer.writerow(["id", *attributes])
            columns = ["id", *columns]
        else:
            writer.writerow(["ltable_id", "rtable_id"])
        indices = [header.index(col) for col in columns]
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Malformed row {reader.line_num}: {source}")
            values = [row[i] for i in indices]
            if endpoints is None:
                key = values[0]
                if "year" in attributes:
                    i = 1 + attributes.index("year")
                    values[i] = values[i][:4]
            else:
                left, right = key = tuple(values)
                if left not in endpoints[0] or right not in endpoints[1]:
                    raise ValueError(f"Unknown link endpoint: {source}")
            if not key or key in keys:
                raise ValueError(f"Missing or duplicate key: {source}")
            keys.add(key)
            writer.writerow(values)
    if len(keys) != table["rows"]:
        raise ValueError(f"Unexpected row count: {source}")
    _check(target, table["prepared_sha256"])
    return keys


def _download(directory, name, table):
    source = MANIFEST["source"]
    path = directory / table["file"]
    url = (f"https://raw.githubusercontent.com/{source['repository']}/{source['commit']}/"
           f"{source['path']}/{name}/{table['file']}")
    try:
        with urlopen(url, timeout=120) as response, path.open("wb") as stream:
            copyfileobj(response, stream)
    except OSError as error:
        raise RuntimeError(f"Unable to download {url}: {error}") from error
    return path


def prepare(source_dir, output_dir):
    """Prepare a fresh directory. Pass None as source_dir to fetch the pinned CSVs."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        root = Path(temp) / "prepared"
        for name, spec in MANIFEST["datasets"].items():
            directory = root / name
            directory.mkdir(parents=True)
            endpoints = []
            for side in ("left", "right", "matches"):
                table = spec[side]
                source = (_download(Path(temp), name, table) if source_dir is None
                          else Path(source_dir) / name / table["file"])
                ids = _convert(source, directory / f"{side}.csv", table, spec["attributes"],
                               endpoints if side == "matches" else None)
                if side != "matches":
                    endpoints.append(ids)
        root.rename(output_dir)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-dir", type=Path, help="pyJedAI data/ccer directory")
    source.add_argument("--download", action="store_true", help="Download the pinned pyJedAI tables")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.source_dir, args.output_dir))
