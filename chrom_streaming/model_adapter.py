"""The timed 8-bit Yggdrasil CPU kernel (cpu/ygg.cpp), driven through ygg_stream.cpp.

  score(codes, reset_before) -> float32 bits per base, bits[t] = -log2 p(x[t] | x[<t]), NaN where x[t] is N and at
      t = 0. The state is carried across the whole array and zeroed before x[t] is consumed wherever reset_before[t]
      (common.py states the convention; it is the paper's).
  time_per_step(stream, warmup, rounds, steps) -> microseconds per base, Section J protocol, via `ygg time`.
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from common import HERE, N_CODE


class YggdrasilKernel:
    """model_bin: model.bin written by cpu/export.py (table mode, as Tables 8 and 14).
    binary: ygg_stream (AVX-512 VNNI, for timing) or ygg_stream_simde (any x86, identical bits, not for timing);
    default: whichever is built, ygg_stream first. N is a token, as in training; its bits are NaN here (the hg38 test
    split has 6 N in 253.9M bases)."""

    def __init__(self, model_bin, binary=None, workdir=None):
        self.model_bin = str(model_bin)
        if not Path(self.model_bin).exists():
            raise SystemExit(f"{model_bin} not found: python cpu/export.py --npz <ckpt> --out {model_bin}")
        cands = [binary] if binary else [HERE / "ygg_stream", HERE / "ygg_stream_simde"]
        found = [str(c) for c in cands if c and Path(c).exists()]
        if not found:
            raise SystemExit("build the kernel first: make -C chrom_streaming ygg_stream (or ygg_stream_simde)")
        self.binary = found[0]
        self.portable = self.binary.endswith("_simde")
        self.workdir = workdir
        self.name = f"Yggdrasil {Path(self.model_bin).stem} (8-bit kernel{', SIMDe' if self.portable else ''})"
        self.last_run = None

    def score(self, codes, reset_before):
        with tempfile.TemporaryDirectory(dir=self.workdir) as tmp:
            x, r, o = (os.path.join(tmp, f) for f in ("x.u8", "reset.u8", "bits.f32"))
            np.asarray(codes, np.uint8).tofile(x)
            np.asarray(reset_before, np.uint8).tofile(r)
            res = subprocess.run([self.binary, "bits", self.model_bin, x, r, o], check=True, capture_output=True,
                                 text=True)
            self.last_run = json.loads(res.stdout.strip().splitlines()[-1])
            bits = np.fromfile(o, np.float32)
        bits[np.asarray(codes) == N_CODE] = np.nan
        return bits

    def time_per_step(self, stream, warmup, rounds, steps):
        """`ygg time --warm warmup --seg steps` over warmup + rounds * steps tokens; returns the kernel's median over
        the rounds in µs (it does not print the rounds individually)."""
        stream = np.asarray(stream[: warmup + rounds * steps], np.int32)
        with tempfile.TemporaryDirectory(dir=self.workdir) as tmp:
            x = os.path.join(tmp, "x.i32")
            stream.tofile(x)
            out = subprocess.run([self.binary, "time", self.model_bin, x, "--seg", str(steps), "--warm",
                                  str(warmup)], check=True, capture_output=True, text=True).stdout
        kv = dict(t.split("=", 1) for t in out.split() if "=" in t)
        self.last_run = {k: kv[k] for k in ("median", "mean", "min", "max", "cpu") if k in kv}
        return float(kv["median"]) / 1000
