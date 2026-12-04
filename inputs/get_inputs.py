"""Download the public analysis inputs and the mgproc reference implementation."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import tarfile
from urllib.request import urlopen

OSF = "https://api.osf.io/v2/nodes/8amqp/files/osfstorage/"
DERIVATIONS = OSF + "67acd34b4f00795118c5c195/?page%5Bsize%5D=100"
MATERIALS = {
    "RelativeClauseSet.csv": "9eycn",
    "MGTenure.csv": "rmy87",
    "items_RelativeClause.gpt2.csv.scaled": "e7zr2",
    "items_RelativeClause.lstm.csv.scaled": "bdx2j",
}
MGPROC = "8e22f3705e5cb2767b64996172377343c34d32af"


def fetch(url, target):
    if target.is_file() and target.stat().st_size:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with urlopen(url, timeout=90) as response, partial.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    partial.replace(target)
    return target


def obtain(destination):
    batches = [
        (f"https://osf.io/download/{key}/", destination / name)
        for name, key in MATERIALS.items()
    ]
    next_url = DERIVATIONS
    index = 0
    while next_url:
        index += 1
        listing = fetch(next_url, destination / f"mg-derivations-index-{index}.json")
        page = json.loads(listing.read_bytes())
        for entry in page["data"]:
            name = entry["attributes"]["name"]
            batches.append(
                (entry["links"]["download"], destination / "derivations" / name)
            )
        next_url = page["links"]["next"]
    with ThreadPoolExecutor(max_workers=10) as pool:
        for name in pool.map(lambda args: fetch(*args), batches):
            print(name)

    archive = fetch(
        f"https://codeload.github.com/CompLab-StonyBrook/mgproc/tar.gz/{MGPROC}",
        destination / f"mgproc-{MGPROC}.tar.gz",
    )
    unpacked = destination / f"mgproc-{MGPROC}"
    if not (unpacked / "mgproc.py").is_file():
        with tarfile.open(archive) as saved:
            saved.extractall(destination, filter="data")
    print(f"mgproc: {unpacked}")


if __name__ == "__main__":
    obtain(Path(sys.argv[1]))
