#!/usr/bin/env bash
#SBATCH --partition=cpu
#SBATCH --array=0-7
#SBATCH --job-name=ygg-validation
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:15:00
#SBATCH --output=logs/validation-%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
grep -q avx512_vnni /proc/cpuinfo
srun --cpu-bind=threads python -u -m cpu.streaming.validation "results/streaming/${1:?run ID}/regions" --job "$SLURM_ARRAY_TASK_ID"
