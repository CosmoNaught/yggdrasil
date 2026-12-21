"""Per-step CPU latency, following the paper's Section J protocol.

One pinned core, batch 1, full next-base distribution per step, streaming real test bases with the state carried;
skip 10,000 warm-up steps, then the median over 5 rounds of the mean time per step over 2,000 steps.
"""
import argparse
import json
import os

from common import Inputs
from model_adapter import YggdrasilKernel
from score_stream import add_model_args


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_model_args(ap)
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=10_000)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=2_000)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {a.core})  # inherited by the kernel subprocess
    d = Inputs(a.fasta, a.chrom, a.folds, a.limit)
    stream = d.codes[d.test]
    need = a.warmup + a.rounds * a.steps
    if len(stream) < need:
        raise SystemExit(f"need {need} test bases, have {len(stream)}")

    model = YggdrasilKernel(a.model_bin, a.binary, a.out)
    us = model.time_per_step(stream, a.warmup, a.rounds, a.steps)
    res = dict(model=model.name, us_per_base=us, core=a.core, kernel=model.last_run, portable_build=model.portable,
               protocol=f"Section J: 1 core, batch 1, warm-up {a.warmup}, median of {a.rounds} x {a.steps} steps")
    with open(f"{a.out}/timing.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
