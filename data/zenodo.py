"""Shared layout and anonymous access for the versioned ZeroER++ dataset."""
from hashlib import sha256
from http.client import IncompleteRead
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZIP_STORED, ZipFile

from exp.config import MODEL

# Version DOI 10.5281/zenodo.25582807.
RECORD_ID = "25582807"


def file_url(name):
    return f"https://zenodo.org/api/records/{RECORD_ID}/files/{quote(name, safe='')}/content"


def original_archives(items):
    """Keep record-only downloads separate and isolate the reviewer inputs."""
    groups = {}
    for item in items:
        dataset, kind = item["dataset"], item["kind"]
        model = item.get("model")
        reviewer = kind == "raw" or model == "codefuse-ai_F2LLM-v2-4B" or (
            model == MODEL and kind == "records")
        if (dataset == "dblp_scholar" and kind == "attributes") or (
                dataset == "fodors_zagats" and reviewer):
            group = dataset
        else:
            group = "other"
        label = "tables" if kind == "raw" else f"{model}-{kind}"
        name = f"original-{label}-{group}.zip"
        groups.setdefault(name, []).append(item)
    return groups


def fetch(url, destination):
    """Stream to a caller-owned temporary path. Callers verify before installing."""
    request = Request(url, headers={"User-Agent": "ZeroERpp/1.0 (+https://github.com/mdarm/ZeroERpp)"})
    try:
        with urlopen(request, timeout=120) as response, Path(destination).open("wb") as out:
            shutil.copyfileobj(response, out, length=8 * 1024 * 1024)
    except (URLError, TimeoutError, IncompleteRead, ConnectionError) as error:
        raise RuntimeError(f"Download failed for {url} ({error}). "
                           "Rerun to reuse verified files.") from error


def install_archive(name, entries, root, wanted=None):
    """Read only manifest paths. Verify each selected file before installing it."""
    url = file_url(name)
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    print(f"Downloading {name} from Zenodo", flush=True)
    with TemporaryDirectory(dir=root) as temp:
        archive, part = Path(temp) / name, Path(temp) / "member"
        fetch(url, archive)
        with ZipFile(archive) as source:
            if sorted(source.namelist()) != sorted(item["path"] for item in entries):
                raise ValueError(f"Unexpected archive members in {name}")
            for item in entries:
                relative = item["path"]
                if wanted is not None and relative not in wanted:
                    continue
                if Path(relative).is_absolute() or ".." in Path(relative).parts:
                    raise ValueError(f"Invalid manifest path: {relative}")
                info = source.getinfo(relative)
                if info.compress_type != ZIP_STORED or ("bytes" in item and info.file_size != item["bytes"]):
                    raise ValueError(f"Unexpected format or size for {relative}")
                digest = sha256()
                with source.open(info) as member, part.open("wb") as out:
                    while block := member.read(8 * 1024 * 1024):
                        digest.update(block)
                        out.write(block)
                if digest.hexdigest() != item["sha256"]:
                    raise ValueError(f"Checksum mismatch for {relative}")
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                part.replace(path)
