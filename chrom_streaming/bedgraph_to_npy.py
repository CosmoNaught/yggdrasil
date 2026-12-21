"""Expand a bedGraph (e.g. from bigWigToBedGraph) to a per-base float32 array.

usage: python bedgraph_to_npy.py in.bedGraph genome.fa(.gz) chrom out.npy
Bases with no value are NaN.
"""
import sys

import numpy as np
import pandas as pd

from common import read_fasta

bg, fasta, chrom, out = sys.argv[1:5]
_, seq = read_fasta(fasta, chrom)
arr = np.full(len(seq), np.nan, np.float32)
for chunk in pd.read_csv(bg, sep="\t", header=None, comment="#",
                         names=["chrom", "start", "end", "v"], chunksize=5_000_000):
    chunk = chunk[chunk["chrom"] == chrom]
    lens = (chunk["end"] - chunk["start"]).values
    idx = np.repeat(chunk["start"].values, lens) + (
        np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
    arr[idx] = np.repeat(chunk["v"].values.astype(np.float32), lens)
np.save(out, arr)
print(f"{out}: {np.isfinite(arr).sum():,} of {len(arr):,} bases have a value")
