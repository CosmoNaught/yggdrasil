"""Stream a whole chromosome base by base and save per-base bits.

Two passes over the full chromosome:
  stream : state carried from the first base to the last (zero state at t = 0 only)
  reset  : state zeroed at the start of every `window`-base window of each merged test interval
           (the protocol behind the paper's reported bits)
Bits are later read only at held-out test positions; earlier bases are context, as in real use.
The stream pass is timed end to end (wall clock of the whole chromosome).
"""
import argparse
import json
import os
import time

import numpy as np

from common import Inputs, window_resets
from model_adapter import YggdrasilKernel


def add_model_args(ap):
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--chrom", required=True)
    ap.add_argument("--folds", help="BED chrom start end fold; omit for a held-out species (all bases are test)")
    ap.add_argument("--limit", type=int, help="use only the first LIMIT bases (smoke tests)")
    ap.add_argument("--model-bin", required=True, help="model.bin written by cpu/export.py")
    ap.add_argument("--binary", help="ygg_stream or ygg_stream_simde (default: whichever is built)")
    ap.add_argument("--out", default="results")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    ap.add_argument("--window", type=int, default=1024)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    d = Inputs(a.fasta, a.chrom, a.folds, a.limit)
    model = YggdrasilKernel(a.model_bin, a.binary, a.out)

    reset_stream = np.zeros(d.n, bool)
    reset_stream[0] = True
    t0, c0 = time.perf_counter(), time.process_time()
    bits_stream = model.score(d.codes, reset_stream)
    wall_s, cpu_s = time.perf_counter() - t0, time.process_time() - c0
    kernel_stream = model.last_run

    bits_reset = model.score(d.codes, window_resets(d.test_iv, d.n, a.window))
    kernel_reset = model.last_run

    np.save(f"{a.out}/bits_stream.npy", bits_stream)
    np.save(f"{a.out}/bits_reset.npy", bits_reset)
    meta = dict(
        chrom=d.chrom, model=model.name, length=int(d.n), non_n=int((d.codes < 4).sum()),
        test_bases=int((d.test & (d.codes < 4)).sum()), test_intervals_merged=int(len(d.test_iv[0])),
        held_out_species=a.folds is None, window=a.window,
        stream_wall_seconds=wall_s, stream_cpu_seconds=cpu_s,
        kernel_stream=kernel_stream, kernel_reset=kernel_reset,
        portable_build=model.portable,
        note=("stream_wall_seconds is the full-chromosome pass including file I/O; kernel_stream.seconds is the "
              "kernel's own stepping time. A SIMDe (portable) build gives the paper's bits but not its timings."),
    )
    with open(f"{a.out}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
