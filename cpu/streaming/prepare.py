"""Prepare a chromosome and its UCSC hg38 annotations after python -m tasks.prepare hg38."""

import argparse
import gzip

import fsspec
import numpy as np
import pybigtools

from tasks.prepare import fetch
from tasks.text import DATA

from .common import Inputs, read_fasta

UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38"


def extract_bed(source, dest, chrom, columns):
    with gzip.open(source, "rt") as src, dest.open("w") as out:
        for line in src:
            row = line.rstrip().split("\t")
            if row[columns[0]] == chrom:
                print(*(row[i] for i in columns), sep="\t", file=out)


def prepare(chrom):
    raw = DATA / "raw" / "hg38_basenji"
    cache = DATA / "raw" / "ucsc"
    sizes = fetch(f"{UCSC}/bigZips/hg38.chrom.sizes", cache / "hg38.chrom.sizes")
    n = int(dict(line.split() for line in sizes.read_text().splitlines())[chrom])
    out = DATA / "streaming" / chrom
    out.mkdir(parents=True, exist_ok=True)
    fasta = out / "sequence.fa"
    if not fasta.exists():
        _, seq = read_fasta(raw / "hg38.ml.fa.gz", chrom)
        if len(seq) != n:
            raise ValueError("Basenji and UCSC chromosome lengths differ")
        fasta.write_bytes(f">{chrom}\n".encode() + seq + b"\n")
        del seq
    d = Inputs(fasta, chrom, raw / "sequences_human.bed")
    if d.n != n:
        raise ValueError(f"Expected {n} bases in {fasta}")
    print(f"{chrom} has {n:,} bases, {d.test.sum():,} unique test positions")
    for table, name, columns in (("rmsk", "rmsk", [5, 6, 7, 10, 11]), ("cpgIslandExt", "cpg", [1, 2, 3])):
        source = fetch(f"{UCSC}/database/{table}.txt.gz", cache / f"{table}.txt.gz")
        extract_bed(source, out / f"{name}.bed", chrom, columns)
    path = out / "phylop.npy"
    if not path.exists():
        # Read contiguous ranges in large blocks. Direct remote bigWig access makes many tiny requests.
        url = f"{UCSC}/phyloP100way/hg38.phyloP100way.bw"
        with fsspec.open(url, block_size=8 << 20, cache_type="blockcache") as remote:
            track = pybigtools.open(remote)
            if track.chroms(chrom) != n:
                raise ValueError("phyloP and FASTA chromosome lengths differ")
            values = np.empty(n, np.float32)
            for start in range(0, n, 5_000_000):
                end = min(n, start + 5_000_000)
                values[start:end] = track.values(chrom, start, end, fillna=None)
                print(f"phyloP through {end:,}")
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, values)
        tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chrom", nargs="?", default="chr14")
    prepare(parser.parse_args().chrom)
