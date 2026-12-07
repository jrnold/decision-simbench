"""Download the pinned SimBench CSVs. The .pkl files are skipped: unpickling runs code."""

import hashlib
import urllib.request
from pathlib import Path

from simbench_di import SIMBENCH_REPO, SIMBENCH_REVISION, SPLITS

RAW = Path("data/raw/simbench")


def fetch(out=RAW):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in SPLITS.values():
        dest = out / f"{name}.csv"
        if not dest.exists():
            url = f"https://huggingface.co/datasets/{SIMBENCH_REPO}/resolve/{SIMBENCH_REVISION}/{name}.csv"
            with urllib.request.urlopen(url) as r:
                dest.write_bytes(r.read())
        report[dest.name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    return report
