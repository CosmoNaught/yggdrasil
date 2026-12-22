#!/usr/bin/env bash
# Run from the repository root with the Python environment activated.
set -euo pipefail
mkdir -p logs
data=${YGGDRASIL_DATA:-data}
for file in build/ygg build/hg38_{small,large}.bin "$data/raw/hg38_basenji/sequences_human.bed" \
        "$data"/streaming/chr14/{sequence.fa,rmsk.bed,cpg.bed,phylop.npy}; do
    [[ -s "$file" ]] || { echo "Missing $file" >&2; exit 1; }
done
job=$(sbatch --parsable cpu/streaming/benchmark.sbatch)
job=${job%%;*}
echo "Timing array $job"
analysis=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="aftercorr:$job" cpu/streaming/analyze.sbatch "$job")
echo "Analysis array ${analysis%%;*}"
sbatch -p cpu -c1 --mem=1G -t 00:05:00 --job-name=ygg-report --output=logs/report-%j.log \
    --kill-on-invalid-dep=yes --dependency="afterok:${analysis%%;*}" \
    --wrap="python -m cpu.streaming.report results/streaming/$job"
echo "Results in results/streaming/$job/"
