#!/usr/bin/env bash
#SBATCH --job-name=ygg-replicate
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/replicate-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
grep -q avx512_vnni /proc/cpuinfo
srun --cpu-bind=threads python -u -m cpu.streaming.replicate "results/streaming/$SLURM_JOB_ID/timings"
