# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Download Online Retail II (UCI, CC BY 4.0), check its checksum and extract the workbook.

Usage: python tools/fetch_retail.py <cache dir> <output .xlsx>
"""
import hashlib
import pathlib
import sys
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ZIP_SHA256 = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
XLSX_SHA256 = "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"
MEMBER = "online_retail_II.xlsx"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(cache, out):
    zpath = pathlib.Path(cache) / "online_retail_II.zip"
    if not zpath.exists():
        urllib.request.urlretrieve(URL, zpath)
    if sha(zpath) != ZIP_SHA256:
        sys.exit(f"checksum mismatch for {zpath}: the file at the source changed or the download is broken")
    with zipfile.ZipFile(zpath) as z:
        data = z.read(MEMBER)                      # one named member only, written to a path we choose
    pathlib.Path(out).write_bytes(data)
    if sha(out) != XLSX_SHA256:
        sys.exit("checksum mismatch for the extracted workbook")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
