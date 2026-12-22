#!/usr/bin/env bash
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --array=0-1%1
#SBATCH --job-name=ygg-chr14
#SBATCH --output=logs/stream-%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sizes=(small large)
id=hg38_${sizes[$SLURM_ARRAY_TASK_ID]}
data=${YGGDRASIL_DATA:-data}
out=results/streaming/$SLURM_ARRAY_JOB_ID/$id
mkdir -p "$out"
grep -q avx512_vnni /proc/cpuinfo
g++ --version
srun --cpu-bind=threads python -u -m cpu.streaming.run --binary build/ygg --model "build/$id.bin" \
    --fasta "$data/streaming/chr14/sequence.fa" --folds "$data/raw/hg38_basenji/sequences_human.bed" --out "$out"
