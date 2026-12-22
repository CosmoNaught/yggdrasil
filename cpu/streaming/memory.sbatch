#!/usr/bin/env bash
#SBATCH --partition=cpu
#SBATCH --array=0-1
#SBATCH --job-name=ygg-memory
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=logs/memory-%A_%a.log
set -euo pipefail
sizes=(small large)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun --cpu-bind=threads python -u -m cpu.streaming.memory "results/streaming/${1:?run ID}" \
  "results/streaming/${2:?original benchmark ID}" "${sizes[$SLURM_ARRAY_TASK_ID]}"
