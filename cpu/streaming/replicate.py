"""Repeat chr14 timings, preserving state between the measured million-input segments."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from tasks.text import DATA

from .common import Inputs
from .run import timed


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def measure(root, binary, rounds):
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    d = Inputs(DATA / "streaming/chr14/sequence.fa", "chr14", DATA / "raw/hg38_basenji/sequences_human.bed")
    workloads = {"test": d.codes[d.test], "full": d.codes}
    models = {size: Path(f"build/hg38_{size}.bin") for size in ("small", "large")}
    root.mkdir(parents=True, exist_ok=False)
    meta = {
        "node": os.getenv("SLURMD_NODENAME"),
        "job": os.getenv("SLURM_JOB_ID"),
        "core": core,
        "cpu": next(
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        "models": {k: digest(v) for k, v in models.items()},
        "binary": digest(binary),
        "rounds": rounds,
    }
    (root / "meta.json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)
    with tempfile.TemporaryDirectory() as tmp, (root / "passes.jsonl").open("w") as results:
        for i in range(rounds):
            order = 1 if i % 2 == 0 else -1
            for size in list(models)[::order]:
                model = models[size]
                latency = timed(binary, model, workloads["test"][:20000], Path(tmp), warm=10000, segment=2000)
                for scope in list(workloads)[::order]:
                    codes = workloads[scope]
                    name = f"{size}_{scope}_{i + 1}"
                    trace = root / f"{name}.csv"
                    measurement = timed(binary, model, codes, Path(tmp), trace=trace)
                    if measurement["core"] != core:
                        raise RuntimeError("CPU affinity changed")
                    edges = np.arange(0, len(codes), measurement["segment"])
                    n_counts = np.add.reduceat(codes == 4, edges, dtype=np.int64)
                    segment = np.genfromtxt(trace, delimiter=",", names=True)
                    np.testing.assert_array_equal(segment["start"], edges)
                    np.testing.assert_array_equal(segment["end"], np.r_[edges[1:], len(codes)])
                    lengths = segment["end"] - segment["start"]
                    if not np.isclose(
                        measurement["seconds"], np.dot(lengths, segment["ns_per_token"]) * 1e-9, rtol=0.001
                    ):
                        raise RuntimeError("Segment times do not reproduce pass time")
                    row = {
                        "size": size,
                        "scope": scope,
                        "round": i + 1,
                        "section_j_us": latency["median_us"],
                        "trace": trace.name,
                        "ambiguous": n_counts.tolist(),
                        **measurement,
                    }
                    print(json.dumps(row), file=results, flush=True)
                    print(name, measurement, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/ygg"))
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    measure(args.output, args.binary, args.rounds)
