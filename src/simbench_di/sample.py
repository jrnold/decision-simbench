"""Stratified sample of the suite, in the spirit of the kit's `suite sample`."""

import gzip
import hashlib
from collections import defaultdict

from simbench_di.build import dumps
from simbench_di.score import read_jsonl


def sample(rows_path, n, out_path, seed=20260919):
    """Round-robin over benchmarks, each in a seeded hash order, until `n` rows are taken."""
    by_track = defaultdict(list)
    for r in read_jsonl(rows_path):
        by_track[r["_evaluation"]["track"]].append(r)
    ranked = {
        t: sorted(rs, key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())
        for t, rs in by_track.items()
    }
    chosen, depth = [], 0
    while len(chosen) < n and any(depth < len(rs) for rs in ranked.values()):
        for t in sorted(ranked):
            if len(chosen) < n and depth < len(ranked[t]):
                chosen.append(ranked[t][depth])
        depth += 1
    chosen.sort(key=lambda r: r["id"])
    # mtime=0 so the same sample is the same bytes, and DVC sees no change on a rerun.
    with (
        open(out_path, "wb") as raw,  # noqa: PTH123  # gzip writer takes a file object
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz,
    ):
        for r in chosen:
            gz.write((dumps(r) + "\n").encode())
    return {"rows": len(chosen), "benchmarks": len(ranked), "path": str(out_path)}
