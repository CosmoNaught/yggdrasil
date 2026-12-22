"""Score disjoint Basenji test regions without carrying state across gaps or splits."""

import argparse
import gzip
import json
import tempfile
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np

from tasks.text import DATA

from .common import merge_intervals
from .replicate import digest
from .run import score

# All sites in the same interval have the same input stream, including N tokens.
# The shifted condition starts with a half-window, then uses ordinary 1024-base windows.
CONDITIONS = {"carry": (None, 0), "reset": (1024, 0), "shift": (1024, 512), "long": (8192, 0)}
JOBS = [(size, condition) for size in ("small", "medium", "large") for condition in ("carry", "reset")]
JOBS += [("large", "shift"), ("large", "long")]


def regions(bed, tokens):
    """Reconstruct genomic order from the shuffled, overlapping BED rows underlying test.u8."""
    by_chrom = defaultdict(list)
    offset = 0
    with bed.open() as f:
        for line in f:
            name, start, end, fold = line.split()
            start, end = int(start), int(end)
            if fold == "test":
                by_chrom[name].append((start, end, offset))
                offset += end - start
    if offset != len(tokens):
        raise ValueError("Test split and BED disagree")
    intervals, pieces = [], []
    cursor = 0
    for chrom, source in sorted(by_chrom.items()):
        ordered = sorted(source)
        starts, ends, _ = zip(*ordered)
        starts, ends = merge_intervals(starts, ends, max(ends))
        i = 0
        for left, right in zip(starts.tolist(), ends.tolist()):
            piece = np.full(right - left, 255, np.uint8)
            while i < len(ordered) and ordered[i][0] < right:
                start, end, offset = ordered[i]
                dest = piece[start - left : end - left]
                src = tokens[offset : offset + end - start]
                if ((dest != 255) & (dest != src)).any():
                    raise ValueError(f"Inconsistent overlapping test rows on {chrom}")
                dest[:] = src
                i += 1
            if piece.max() > 4:
                raise ValueError("Uncovered or invalid test token")
            intervals.append({"chrom": chrom, "start": left, "end": right, "offset": cursor})
            pieces.append(piece)
            cursor += len(piece)
    return intervals, np.concatenate(pieces)


def repeat_mask(intervals, n, table):
    """Clip each repeat to the union of test intervals, including any partial overlaps."""
    per_chrom = defaultdict(list)
    for iv in intervals:
        per_chrom[iv["chrom"]].append(iv)
    ends = {c: [iv["end"] for iv in rows] for c, rows in per_chrom.items()}
    mask = np.zeros(n, bool)
    with gzip.open(table, "rt") as f:
        for line in f:
            chrom, s, e = line.split("\t", 8)[5:8]
            if chrom not in per_chrom:
                continue
            s, e = int(s), int(e)
            rows = per_chrom[chrom]
            i = bisect_right(ends[chrom], s)
            while i < len(rows) and rows[i]["start"] < e:
                iv = rows[i]
                base = iv["offset"] - iv["start"]
                mask[base + max(iv["start"], s) : base + min(iv["end"], e)] = True
                i += 1
    return mask


def resets(intervals, n, condition):
    period, phase = CONDITIONS[condition]
    mask = np.zeros(n, bool)
    for iv in intervals:
        s = iv["offset"]
        end = s + iv["end"] - iv["start"]
        mask[s] = True
        if period:
            mask[s + phase : end : period] = True
    return mask


def prepare(root):
    if any(json.loads((DATA / "hg38/meta.json").read_text())["overlap_bases"].values()):
        raise ValueError("Basenji splits must not overlap")
    tokens = np.memmap(DATA / "hg38/test.u8", np.uint8, mode="r")
    iv, codes = regions(DATA / "raw/hg38_basenji/sequences_human.bed", tokens)
    print(f"{len(iv)} intervals, {len(codes):,} distinct positions", flush=True)
    repeats = repeat_mask(iv, len(codes), DATA / "raw/ucsc/rmsk.txt.gz")
    root.mkdir(parents=True, exist_ok=False)
    (root / "intervals.json").write_text(json.dumps(iv, indent=2))
    np.save(root / "codes.npy", codes)
    np.save(root / "repeat.npy", repeats)
    print(f"RepeatMasker covers {repeats.sum():,} positions")


def evaluate(root, job):
    size, condition = JOBS[job]
    iv = json.loads((root / "intervals.json").read_text())
    codes = np.load(root / "codes.npy", mmap_mode="r")
    model = Path(f"build/hg38_{size}.bin")
    mask = resets(iv, len(codes), condition)
    out = root / f"{size}_{condition}.npy"
    with tempfile.TemporaryDirectory() as tmp:
        record = score(Path("build/ygg"), model, codes, mask, Path(tmp), out)
    record.update(model_sha256=digest(model), condition=condition, size=size, inputs=len(codes), resets=int(mask.sum()))
    out.with_suffix(".json").write_text(json.dumps(record, indent=2))
    print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--job", type=int, choices=range(len(JOBS)), help="Omit to prepare the shared inputs")
    args = parser.parse_args()
    if args.job is None:
        prepare(args.root)
    else:
        evaluate(args.root, args.job)
