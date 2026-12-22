"""Shared helpers: FASTA/BED reading, token encoding, folds, reset masks.

Reset convention (the kernel's and the paper's): reset_before[t] zeroes the state before x[t] is consumed. x[t] is
still predicted from the old state, and x[t+1] from x[t] alone. tasks.text.windows works the same way: the first
input of each 1,024-base window is scored as the last target of the window before it.
"""

import gzip

import numpy as np

from tasks.prepare import LUT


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


def merge_intervals(starts, ends, length):
    """Sorted union of half-open intervals, clipped to [0, length) -> (starts, ends)."""
    starts, ends = np.clip(np.asarray([starts, ends], dtype=np.int64), 0, length)
    valid = ends > starts
    starts, ends = starts[valid], ends[valid]
    if len(starts) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    o = np.argsort(starts, kind="stable")
    s, e = starts[o], ends[o]
    reach = np.maximum.accumulate(e)
    new = np.r_[True, s[1:] > reach[:-1]]
    return s[new], np.maximum.reduceat(e, np.flatnonzero(new))


def intervals_to_mask(starts, ends, length):
    mask = np.zeros(length, bool)
    for start, end in zip(*merge_intervals(starts, ends, length)):
        mask[start:end] = True
    return mask


class Inputs:
    """One chromosome as tokens, with the held-out test mask and the merged test intervals.

    folds=None marks the whole chromosome as test (a held-out species, e.g. a mouse chromosome).
    limit truncates the chromosome to its first `limit` bases (smoke tests).
    """

    def __init__(self, fasta, chrom, folds=None, limit=None):
        self.chrom, seq = read_fasta(fasta, chrom)
        self.codes = encode(seq[:limit])
        n = self.n = len(self.codes)
        if folds is None:
            self.test_iv = (np.array([0]), np.array([n]))
        else:
            starts, ends = [], []
            with open(folds) as bed:
                for line in bed:
                    if line.startswith("#") or not line.strip():
                        continue
                    name, start, end, fold = line.split()[:4]
                    if name != chrom:
                        continue
                    if fold != "test":
                        raise ValueError(f"{chrom} is not wholly held out by {folds}")
                    starts.append(int(start))
                    ends.append(int(end))
            self.test_iv = merge_intervals(starts, ends, n)
        self.test = intervals_to_mask(*self.test_iv, n)
        if not self.test.any():
            raise ValueError(f"{chrom} has no test bases in the selected region")
        # At each interval start the target is predicted from the preceding gap, before the reset.
        self.scored = self.test & (self.codes < 4)
        self.scored[self.test_iv[0]] = False
        if not self.scored.any():
            raise ValueError("No eligible ACGT targets after the first input of each interval")


def window_resets(test_iv, length, window):
    """Reset immediately before each window's first input."""
    if window < 1:
        raise ValueError("Window length must be positive")
    reset = np.zeros(length, bool)
    for start, end in zip(*test_iv):
        reset[start:end:window] = True
    return reset


def window_position(test_iv, length, window):
    """Context available to predict each target, 1 through window. Zero means outside the comparison."""
    pos = np.zeros(length, np.int32)
    for start, end in zip(*test_iv):
        pos[start + 1 : end] = np.arange(end - start - 1, dtype=np.int32) % window + 1
    return pos
