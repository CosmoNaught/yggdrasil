#!/usr/bin/env bash
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-1
#SBATCH --job-name=ygg-figures
#SBATCH --output=logs/figures-%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sizes=(small large)
id=hg38_${sizes[$SLURM_ARRAY_TASK_ID]}
data=${YGGDRASIL_DATA:-data}
region="$data/streaming/chr14"
python -u -m cpu.streaming.analyze --fasta "$region/sequence.fa" --chrom chr14 \
    --folds "$data/raw/hg38_basenji/sequences_human.bed" --rmsk "$region/rmsk.bed" --cpg "$region/cpg.bed" \
    --phylop "$region/phylop.npy" --results "results/streaming/${1:?benchmark array job ID}/$id"
