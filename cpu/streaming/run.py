"""Benchmark the full next-base distribution and score a chromosome on one CPU thread."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from tasks.text import WINDOW

from .common import Inputs, window_resets


def kernel(binary, mode, model, *args):
    stdout = subprocess.check_output([binary, mode, model, *map(str, args)], text=True)
    print(stdout.strip(), flush=True)
    return dict(t.split("=", 1) for t in stdout.split() if "=" in t)


def timed(binary, model, codes, tmp, warm=0, segment=1_000_000, trace=None):
    """With --warm 0, time every step from zero state, without an untimed first pass."""
    tokens = tmp / "x.i32"
    codes.astype(np.int32).tofile(tokens)
    extra = [] if trace is None else ["--trace", trace]
    kv = kernel(binary, "time", model, tokens, "--warm", warm, "--seg", segment, *extra)
    if int(kv["tokens"]) != len(codes):
        raise ValueError("Timing stream length mismatch")
    n = len(codes) - warm
    return {
        "tokens": n,
        "seconds": float(kv["seconds"]),
        "mean_us": float(kv["seconds"]) * 1e6 / n,
        "median_us": float(kv["median"]) / 1000,
        "warmup": warm,
        "segment": segment,
        "core": int(kv["cpu"]),
        "thp_kb": int(kv["thp_kB"]),
    }


def score(binary, model, codes, reset, tmp, output):
    """Time the scoring process including input/output files, independently of ygg time."""
    start = time.perf_counter()
    x, r, f = (tmp / name for name in ("x.u8", "reset.u8", "bits.f32"))
    codes.tofile(x)
    reset.tofile(r)
    kv = kernel(binary, "bits", model, x, r, f)
    bits = np.fromfile(f, np.float32)
    if bits.shape != codes.shape or not np.isnan(bits[0]) or not np.isfinite(bits[1:]).all():
        raise ValueError("Invalid kernel output")
    bits[codes == 4] = np.nan
    np.save(output, bits)
    return {"wall_seconds": time.perf_counter() - start, "kernel_seconds": float(kv["seconds"]), "core": int(kv["cpu"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--chrom", default="chr14")
    ap.add_argument("--folds", help="Basenji BED, omit only for an independently held-out sequence")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--binary", type=Path, default=Path("cpu/ygg"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", type=int, default=WINDOW["hg38"])
    ap.add_argument("--core", type=int, help="default is the first CPU in the process affinity mask")
    a = ap.parse_args()
    allowed = os.sched_getaffinity(0)
    core = min(allowed) if a.core is None else a.core
    if core not in allowed or a.window < 1:
        ap.error("Select an allowed CPU and a positive window length")
    os.sched_setaffinity(0, {core})
    d = Inputs(a.fasta, a.chrom, a.folds, a.limit)
    test = d.codes[d.test]
    if len(test) < 20_000:
        ap.error("Section J timing needs at least 20,000 test bases")
    a.out.mkdir(parents=True, exist_ok=True)
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    with a.model.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    meta = {
        "chrom": d.chrom,
        "length": d.n,
        "non_n": int((d.codes < 4).sum()),
        "window": a.window,
        "test_bases": len(test),
        "scored_bases": int(d.scored.sum()),
        "merged_intervals": len(d.test_iv[0]),
        "model": a.model.stem,
        "model_sha256": digest,
        "portable_build": a.binary.name.endswith("_simde"),
        "cpu": cpu,
        "core": core,
        "host": socket.gethostname(),
        "job": os.getenv("SLURM_JOB_ID"),
        "node": os.getenv("SLURMD_NODENAME"),
        "partition": os.getenv("SLURM_JOB_PARTITION"),
    }
    print(json.dumps(meta, indent=2), flush=True)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        meta["latency"] = timed(a.binary, a.model, test[:20_000], tmp, warm=10_000, segment=2_000)
        meta["test_stream"] = timed(a.binary, a.model, test, tmp)
        meta["full_stream"] = timed(a.binary, a.model, d.codes, tmp)
        (a.out / "timing.json").write_text(json.dumps(meta, indent=2))
        for name, reset in (("stream", np.zeros(d.n, bool)), ("reset", window_resets(d.test_iv, d.n, a.window))):
            meta[name] = score(a.binary, a.model, d.codes, reset, tmp, a.out / f"bits_{name}.npy")
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
