# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
"""Download the four KONECT networks used in the experiments and check their edge lists.

The networks are not redistributed with this repository. Check their terms at http://konect.cc/ before use.

Usage: python tools/fetch_datasets.py          (KONECT_BASE overrides the download address)
"""
import hashlib
import io
import os
import pathlib
import sys
import tarfile
import urllib.request

BASE = os.environ.get("KONECT_BASE", "http://konect.cc/files")
DEST = pathlib.Path(__file__).resolve().parent.parent / "code" / "datasets" / "new"
EDGES = {   # name -> SHA-256 of the edge list used for the saved results
    "dimacs10-football": "7faf60d43cd987a00751d77a1577b8cb9c68499e6dd200107d8f4b9f4d9b3dfe",
    "dimacs10-polbooks": "de976d569abd18a4eb9e43c2bb20884cab6624d73e6f63129ce9120ecca15454",
    "dimacs10-polblogs": "fa0e6ac95188c1da7789f45f5d1b1088ca7840d1e814e31a4512613c9b6cfb9b",
    "pajek-erdos": "37407fa0e0517c559ec86dd308203a31468f12504df8e126564da2b5f2dff755",
}


def fetch(name, expected):
    target = DEST / f"download.tsv.{name}" / name
    edges = target / f"out.{name}"
    if edges.exists() and hashlib.sha256(edges.read_bytes()).hexdigest() == expected:
        print(f"{name}: already present")
        return True
    url = f"{BASE}/download.tsv.{name}.tar.bz2"
    print(f"{name}: downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as r:
        blob = r.read()
    wanted = {f"out.{name}", f"meta.{name}", f"README.{name}"}
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:bz2") as tar:
        for member in tar.getmembers():
            base = pathlib.PurePosixPath(member.name).name
            if member.isfile() and base in wanted:      # fixed file names only, written where we choose
                (target / base).write_bytes(tar.extractfile(member).read())
    if not edges.exists():
        print(f"{name}: the archive holds no edge list")
        return False
    if hashlib.sha256(edges.read_bytes()).hexdigest() != expected:
        print(f"{name}: WARNING, the edge list differs from the one used for the saved results")
        return False
    print(f"{name}: ok")
    return True


if __name__ == "__main__":
    sys.exit(0 if all([fetch(n, h) for n, h in EDGES.items()]) else 1)
