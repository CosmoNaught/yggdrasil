"""Check bounded-memory CPU scoring against the uninterrupted chr14 pass."""

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from tasks.text import DATA

from .common import encode
from .replicate import digest


def memory_pass(root, reference, size):
    model = Path(f"build/hg38_{size}.bin")
    original = reference / model.stem
    meta = json.loads((original / "meta.json").read_text())
    if digest(model) != meta["model_sha256"]:
        raise ValueError("Reference checkpoint mismatch")
    out = root / "memory"
    out.mkdir(parents=True, exist_ok=True)
    trace = out / f"{size}.csv"
    with tempfile.TemporaryFile() as scores, trace.open("wb") as log:
        with subprocess.Popen(
            ["build/ygg-online", "stream", model], stdin=subprocess.PIPE, stdout=scores, stderr=log
        ) as proc:
            with proc.stdin, (DATA / "streaming/chr14/sequence.fa").open("rb") as fasta:
                if fasta.readline().strip() != b">chr14":
                    raise ValueError("Expected chr14")
                while chunk := fasta.read(65536):
                    proc.stdin.write(encode(chunk.translate(None, b"\n\r")).tobytes())
            if proc.wait():
                raise RuntimeError(f"Scorer failed. See {trace}")
        # Score file is an output sink only. Compare after the measured process exits.
        scores.seek(0)
        ref = np.load(original / "bits_stream.npy", mmap_mode="r")
        matched = 0
        for start in range(0, len(ref), 1000000):
            expected = ref[start : start + 1000000]
            got = np.fromfile(scores, np.float32, count=len(expected))
            keep = np.isfinite(expected)
            if len(got) != len(expected) or not np.array_equal(got[keep], expected[keep]):
                raise ValueError(f"Score mismatch near {start}")
            matched += int(keep.sum())
        if scores.read(1) or len(ref) != meta["length"]:
            raise ValueError("Token count mismatch")
    with trace.open() as f:
        rows = list(csv.DictReader(f))
    if int(rows[-1]["tokens"]) != len(ref):
        raise ValueError("Incomplete memory log")
    result = {
        "inputs": len(ref),
        "identical_finite_targets": matched,
        "peak_mib": int(rows[-1]["peak_kib"]) / 1024,
        "rss_first_million_mib": int(rows[1]["rss_kib"]) / 1024,
        "rss_final_mib": int(rows[-1]["rss_kib"]) / 1024,
        "scope": "Linux scoring process including weights and stdio buffers, excluding Python and disk output",
    }
    (out / f"{size}.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("size", choices=["small", "large"])
    args = parser.parse_args()
    memory_pass(args.root, args.reference, args.size)
