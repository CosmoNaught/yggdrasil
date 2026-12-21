"""Shared helpers: FASTA/BED reading, token encoding, folds, reset masks.

Reset convention (the kernel's and the paper's): reset_before[t] zeroes the state before x[t] is consumed. x[t] is
still predicted from the old state, and x[t+1] from x[t] alone. tasks.text.windows works the same way: the first
input of each 1,024-base window is scored as the last target of the window before it.
"""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# A,C,G,T -> 0..3 (upper or soft-masked lower case), everything else (N) -> 4, as tasks/prepare.py
LUT = np.full(256, 4, np.uint8)
for i, c in enumerate(b"ACGT"):
    LUT[c] = i
    LUT[c + 32] = i
N_CODE = 4


def read_fasta(path, chrom=None):
    """Return (name, sequence bytes) for `chrom` (or the first record)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    chunks, name, take = [], None, False
    with opener(path, "rb") as f:
        for line in f:
            if line.startswith(b">"):
                if take and chunks:
                    break
                name = line[1:].split()[0].decode()
                take = chrom is None or name == chrom
                continue
            if take:
                chunks.append(line.strip())
    if not chunks:
        raise ValueError(f"chromosome {chrom!r} not found in {path}")
    return name, b"".join(chunks)


def encode(seq):
    return LUT[np.frombuffer(seq, np.uint8)]


def read_bed(path, chrom, names):
    df = pd.read_csv(path, sep="\t", header=None, comment="#")
    df = df.iloc[:, : len(names)]
    df.columns = names
    return df[df["chrom"] == chrom].reset_index(drop=True)


def merge_intervals(starts, ends, length):
    """Sorted union of half-open intervals, clipped to [0, length) -> (starts, ends)."""
    if len(starts) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    o = np.argsort(starts, kind="stable")
    s, e = np.clip(np.asarray(starts)[o], 0, length), np.clip(np.asarray(ends)[o], 0, length)
    reach = np.maximum.accumulate(e)
    new = np.r_[True, s[1:] > reach[:-1]]
    return s[new], np.maximum.reduceat(e, np.flatnonzero(new))


def intervals_to_mask(starts, ends, length):
    d = np.zeros(length + 1, np.int32)
    np.add.at(d, np.clip(starts, 0, length), 1)
    np.add.at(d, np.clip(ends, 0, length), -1)
    return np.cumsum(d[:-1]) > 0


class Inputs:
    """One chromosome as tokens, with the held-out test mask and the merged test intervals.

    folds=None marks the whole chromosome as test (a held-out species, e.g. a mouse chromosome).
    limit truncates the chromosome to its first `limit` bases (smoke tests).
    """

    def __init__(self, fasta, chrom, folds=None, limit=None):
        self.chrom, seq = read_fasta(fasta, chrom)
        self.codes = encode(seq[:limit] if limit else seq)
        n = self.n = len(self.codes)
        if folds is None:
            self.test_iv = (np.array([0]), np.array([n]))
        else:
            df = read_bed(folds, chrom, ["chrom", "start", "end", "fold"])
            t = df[df["fold"].astype(str).str.strip() == "test"]
            self.test_iv = merge_intervals(t["start"].values, t["end"].values, n)
        self.test = intervals_to_mask(*self.test_iv, n)
        if not self.test.any():
            raise SystemExit(f"{chrom} has no test bases in {folds}: pick a chromosome with test intervals "
                             "(prep_real.sh prints them; on the Basenji split chr14 is all test, chr21 all train)")


def window_resets(test_iv, length, window):
    """reset_before mask: True at the start of every `window`-base window tiling each merged test interval (the
    paper's 'reset' evaluation). Overlapping Basenji intervals are merged first, so no window is cut short."""
    r = np.zeros(length, bool)
    for s, e in zip(*test_iv):
        r[np.arange(s, min(e, length), window)] = True
    r[0] = True
    return r


def window_position(test_iv, length, window):
    """Tokens consumed since the last window reset, per position (0 at the reset itself)."""
    rst = window_resets(test_iv, length, window)
    return np.arange(length) - np.maximum.accumulate(np.where(rst, np.arange(length), 0))


def md_table(df, digits=3):
    """DataFrame -> GitHub markdown, floats to `digits` places (no tabulate dependency)."""
    def cell(v):
        return f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else f"{v:,}" if isinstance(
            v, (int, np.integer)) else str(v)
    rows = [[cell(v) for v in r] for r in df.itertuples(index=False)]
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(r) + " |" for r in rows])
