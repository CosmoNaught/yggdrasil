#!/usr/bin/env bash
# Inputs for one hg38 chromosome, in the formats the pipeline reads, under chrom_streaming/real/.
#   ./prep_real.sh [chrom]          default chr14: every chr14 interval of the split is test (chr21 is all train)
#
# Sequence and split: the repo's own Basenji files (python -m tasks.prepare hg38), the exact bases and intervals the
# paper trains and tests on. Annotations: UCSC hg38 RepeatMasker, CpG islands, phyloP 100-way (one chromosome read
# from the remote bigWig). Downloads ~170 MB once; phyloP for one chromosome takes a few minutes.
set -euo pipefail
cd "$(dirname "$0")"
CHR=${1:-chr14}
RAW=${YGGDRASIL_DATA:-../data}/raw/hg38_basenji
U=https://hgdownload.soe.ucsc.edu/goldenPath/hg38
[ -f "$RAW/hg38.ml.fa.gz" ] && [ -f "$RAW/sequences_human.bed" ] || {
  echo "missing $RAW: run python -m tasks.prepare hg38 from the repo root first" >&2; exit 1; }
mkdir -p real build

# Split, and how many held-out bases each chromosome has (overlapping Basenji intervals merged).
cp "$RAW/sequences_human.bed" real/folds.bed
python - <<EOF
import pandas as pd
from common import merge_intervals
df = pd.read_csv("real/folds.bed", sep="\t", header=None, names=["chrom", "start", "end", "fold"])
rows = []
for (c, f), g in df.groupby(["chrom", "fold"]):
    s, e = merge_intervals(g.start.values, g.end.values, 1 << 40)
    rows.append((c, f, int((e - s).sum())))
t = pd.DataFrame(rows, columns=["chrom", "fold", "bases"]).pivot(index="chrom", columns="fold", values="bases")
t = t.fillna(0).astype(int).sort_values("test", ascending=False)
print("unique bases per fold (merged intervals), chromosomes with the most test bases first:")
print(t.head(8).to_string())
if "$CHR" not in t.index or t.loc["$CHR", "test"] == 0:
    raise SystemExit("$CHR has no test bases: pick one from the top of this table")
EOF

# The chromosome, as one uncompressed record (fast to reread), checked against the UCSC hg38 length.
if [ ! -s "real/$CHR.fa" ]; then
  python - <<EOF
from common import read_fasta
name, seq = read_fasta("$RAW/hg38.ml.fa.gz", "$CHR")
open("real/$CHR.fa", "wb").write(b">" + name.encode() + b"\n" + seq + b"\n")
print(f"real/$CHR.fa: {len(seq):,} bases")
EOF
fi
wget -q -nc -O real/hg38.chrom.sizes "$U/bigZips/hg38.chrom.sizes" || true
python - <<EOF
from common import read_fasta
n = len(read_fasta("real/$CHR.fa")[1])
ucsc = dict(l.split()[:2] for l in open("real/hg38.chrom.sizes"))
assert int(ucsc["$CHR"]) == n, f"Basenji $CHR has {n} bases, UCSC hg38 {ucsc['$CHR']}: coordinates differ"
EOF

# RepeatMasker and CpG islands. rmsk.txt: 6 genoName 7 genoStart 8 genoEnd 11 repName 12 repClass.
wget -q -nc -P real "$U/database/rmsk.txt.gz" "$U/database/cpgIslandExt.txt.gz"
zcat real/rmsk.txt.gz | awk -v c="$CHR" 'BEGIN{OFS="\t"} $6==c {print $6,$7,$8,$11,$12}' > "real/rmsk.$CHR.bed"
zcat real/cpgIslandExt.txt.gz | awk -v c="$CHR" 'BEGIN{OFS="\t"} $2==c {print $2,$3,$4}' > "real/cpg.$CHR.bed"

# phyloP 100-way for this chromosome only, streamed from the 9.9 GB remote bigWig.
BW2BG=$(command -v bigWigToBedGraph || echo build/bigWigToBedGraph)
if [ ! -x "$BW2BG" ]; then
  wget -q -O build/bigWigToBedGraph https://hgdownload.soe.ucsc.edu/admin/exe/linux.x86_64/bigWigToBedGraph
  chmod +x build/bigWigToBedGraph
fi
if [ ! -s "real/phylop.$CHR.npy" ]; then
  "$BW2BG" -chrom="$CHR" "$U/phyloP100way/hg38.phyloP100way.bw" "real/phylop.$CHR.bedGraph"
  python bedgraph_to_npy.py "real/phylop.$CHR.bedGraph" "real/$CHR.fa" "$CHR" "real/phylop.$CHR.npy"
  rm "real/phylop.$CHR.bedGraph"
fi
wc -l "real/rmsk.$CHR.bed" "real/cpg.$CHR.bed"
echo "ready: ./run_real.sh $CHR <model.npz>"
