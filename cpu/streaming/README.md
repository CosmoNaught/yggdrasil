# Whole-chromosome streaming on one CPU thread

Run from the repository root on a shared filesystem. The benchmark uses the released hg38 checkpoints,
the Basenji split used in training and the table-mode int8 kernel in [cpu/ygg.cpp](../ygg.cpp).
Slurm task 0 runs small and task 1 runs large.

## Prepare the inputs

Use a Python 3.12 environment visible to the compute nodes. Follow the
[checkpoint instructions](../../README.md#checkpoints) to put `hg38_small` and `hg38_large` in
`results/`, including both the NPZ and JSON for each, plus `SHA256SUMS`.

```bash
pip install -e '.[dev,jax,streaming]'
mkdir -p build logs
(cd results && grep -E 'hg38_(small|large)\.' SHA256SUMS | sha256sum -c -)
python -m tasks.prepare hg38
python -m cpu.streaming.prepare chr14
make -B -C cpu ../build/ygg ARCH=sapphirerapids
for id in hg38_small hg38_large; do
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python cpu/export.py \
        --npz "results/$id.npz" --storage table --out "build/$id.bin"
done
```

Run preparation and export on a machine with at least 32 GB available. The data root is
`$YGGDRASIL_DATA` (default `data/`). The preparation step checks the Basenji sequence length against
UCSC hg38 and reads RepeatMasker, CpG islands and the 100-way phyloP bigWig from UCSC.
Downloads are cached under `data/raw/` and chromosome inputs under `data/streaming/chr14/`.
Export calibrates the scales on training windows. Re-export after changing the checkpoints or calibration.

## Verify and launch on Slurm

The commands below assume Sapphire Rapids hosts on the CPU partition. The login host need not support
AVX-512. For another AVX-512 VNNI machine, compile for its architecture and record the change.
The optional SIMDe build described in [cpu/README.md](../README.md) is suitable for scoring tests only.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
YGG=build/ygg srun -p cpu -n1 -c1 --mem=6G python -m pytest -q cpu/tests/test_{kernel,streaming}.py
for id in hg38_small hg38_large; do
    srun -p cpu -n1 -c4 --mem=24G python cpu/check.py --ygg build/ygg \
        --npz "results/$id.npz" --model "build/$id.bin" --int_ref
done
bash cpu/streaming/submit.sh
```

The timing array requests an exclusive node per job and limits the array to one running task.
The child process inherits a single allowed hardware thread. Each analysis runs on a shared CPU node
after its corresponding timing job succeeds. A final job combines both analyses into a draft for Section 5.4.
Inspect `squeue --me -p cpu` and `logs/{stream,figures}-<array_id>_<task>.log`.

## What is measured

- **Full chromosome** includes all 107,043,718 inputs, including ambiguous bases. State starts at zero once.
- **Test union** concatenates five merged intervals in genomic order, with one initial zero state. All 753
  chr14 intervals belong to the test split. They contain 98,697,216 bases counting overlap and 86,442,732
  unique positions. chr21 is in training. The loader rejects chromosomes with non-test intervals.
- Both durations use `ygg time --warm 0` at batch one. The wall clock includes the full next-token
  distribution at each step and excludes file I/O, loading weights, validation and allocation.
  The Section J latency is a separate measurement on test bases after 10,000 warm-up inputs, taking
  the median of five consecutive 2,000-step means. Long-pass throughput can differ from this median.
- **Accuracy** compares two additional full chromosome passes using `ygg bits`. One carries state throughout.
  The other resets before consuming the first input of each 1,024-base window within each merged interval.
  A target is scored before its input reset, so window boundaries have 1,024 bases of prior context.
  Omit each interval's first target, which precedes the first reset, and all ambiguous targets.
  This gives 86,442,727 paired ACGT targets. The last partial window contributes its available targets.
- Table 14 uses the original concatenated split, with overlaps, over 253,885,440 targets in complete
  windows. Its large int8 reset and stream values are 1.569 and 1.563. The corresponding float values
  are 1.567 and 1.560. These numbers are separate from the chr14 comparison. Aggregate loss does not
  establish absence of numerical drift, and Proposition 6 bounds state growth.

## Results

`results/streaming/<benchmark_array_id>/` contains `section_5_4.md` after both analyses, with
`hg38_small/` and `hg38_large/` subdirectories containing the following files.

| Output | Interpretation |
|---|---|
| `timing.json` | Both measured durations, short latency, CPU, pinning, job and model hash |
| `meta.json` | Also includes scoring loop times and scoring wall times from writing tokens to saving arrays |
| `bits_stream.npy`, `bits_reset.npy` | Chromosome-aligned float32 bits, NaN for N and position zero |
| `table_bits.csv`, `table_reset_gap.csv`, `table_reset_ranges.csv` | Paired means, reset minus carried at each context length and in ranges with 95% intervals |
| `table_annotation.csv`, `table_phylop.csv` | Carried-state bits by annotation and conservation |
| `table_wallclock.csv` | Seconds by workload, model and source. Only the two local chromosome durations are measured |
| `fig_main`, `fig_track`, `fig_annotation`, `fig_reset_gap` | PDF and PNG figures |
| `summary.md` | Per-model results, track coordinates and Spearman correlations |

[Reference latencies](paper_cpu_us_per_base.csv) come from Table 8 and Section L. All baseline durations,
the test split and the approximate 3.1 Gb genome are projections. Offline HyenaDNA scores entire windows.
For real-time comparisons use the streaming row.

The reset curve estimates the cost of discarding earlier state at each position. It cannot identify an
exact memory length. Confidence intervals resample 10 kb genomic blocks with replacement 2,000 times
(seed 0), keeping paired predictions together. They quantify variation within chr14 only.

Overlapping repeats use the priority simple/low complexity, other repeats, SINE, LINE. CpG islands form
an independent track. Background excludes repeats and CpG islands. Conservation uses 100 bp bins with
at least 80 paired targets with finite phyloP, weighting bins equally. The repeat-free correlation excludes
any bin touching a repeat. The illustrative 20 kb track is chosen by annotation diversity and fraction
of bases with phyloP above 2 among windows with at least 90% ACGT. The upper axis clips the most extreme
surprisal values for readability. All values contribute to the statistics.

## Small model check on the CPU partition

On a reserved Xeon Gold 6426Y node with one thread and the Sapphire Rapids build, the small model took
97.21 seconds for the test union and 114.13 seconds for the full chromosome. The latter contains
16,475,569 ambiguous bases. The separate full scoring pass, including temporary files and output,
took 123.01 seconds. These are individual runs.

Resetting scored 1.64619 bits per base and carrying the state scored 1.64173. The paired difference was
0.00446 bits per base (95% block bootstrap interval 0.00435 to 0.00457). The mean reset cost was
0.20920 bits at positions 1–16, 0.01316 at 17–128, and −0.00028 at 129–1,024.

## Follow-up checks

These use the original reset and uninterrupted chr14 scores, plus the released medium model.
The follow-up directory is named for the new timing job. Keep the original results for comparison.
Run from the repository root with the same environment and data. Prepare and check `hg38_medium` just
as for small and large above. The same source builds both kernel names. The second binary allows a
separate build for pipe tests while the timing binary is in use.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make -B -C cpu ../build/ygg ../build/ygg-online ARCH=sapphirerapids
original=8383   # original benchmark array ID
run=$(sbatch --parsable cpu/streaming/replicate.sbatch)
run=${run%%;*}
root=results/streaming/$run
common=(-p cpu -n1 -c1 --mem=16G --time=00:20:00 --output=logs/%x-%j.log --kill-on-invalid-dep=yes)
prep=$(sbatch --parsable "${common[@]}" -J regions --wrap="python -m cpu.streaming.validation $root/regions")
evaljob=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:${prep%%;*}" cpu/streaming/validation.sbatch "$run")
mem=$(sbatch --parsable cpu/streaming/memory.sbatch "$run" "$original")
sbatch "${common[@]}" -J discovery --dependency="afterok:${prep%%;*}" \
    --wrap="python -m cpu.streaming.evidence $root --original results/streaming/$original"
effects=$(sbatch --parsable "${common[@]}" -J effects --dependency="afterok:${evaljob%%;*}" \
    --wrap="python -m cpu.streaming.evidence $root")
speed=$(sbatch --parsable "${common[@]}" -J speed --dependency="afterok:$run" \
    --wrap="python -m cpu.streaming.timing_plot $root")
sbatch "${common[@]}" -J review --dependency="afterok:${effects%%;*}:${speed%%;*}:${mem%%;*}" \
    --wrap="python -m cpu.streaming.followup_report $root"
```

- **Timing.** Three fresh passes per model and workload on a reserved CPU node. Order reverses
  on the second round. `time --trace PATH` writes the segment measurements after timing. Plot median
  µs/base with the range across passes. The first 16 million inputs of chr14 are ambiguous. Use
  the concatenated test regions when comparing early and late processing costs.
- **Memory.** The separate `stream` command consumes encoded bytes on stdin, keeps recurrent state
  and writes float32 bits to stdout. The driver feeds 64 KiB chunks and checks all finite scores
  against the original arrays after the process exits. Linux RSS and peak RSS sample the C++ scorer,
  including weights, every million inputs. This check runs on a shared CPU node and supplies no
  latency comparisons.
- **Replication.** Reassemble disjoint intervals from the overlapping BED rows in `test.u8`,
  checking overlap consistency. Reset before each interval's first input, exclude that target and
  ambiguous targets, and apply the same masks to all models. The discovery analysis uses the original
  full chr14 scores. The replication pools the other 18 chromosomes by target count, with independent
  interval starts for every model. These are additional test regions within hg38. They appeared in
  the original full-split evaluation. Per-chromosome results include the isolated chr14 check.
- **Paired effects.** Compute small minus large loss, the two intermediate size differences, and reset
  minus carried loss for the large model. Compare the absolute gains inside and outside repeats first.
  The share of net savings in repeats can exceed 100% if loss rises outside repeats. Jointly resample
  100 kb blocks, truncated at interval boundaries, 2,000 times for percentile intervals. The
  leave-one-chromosome-out table checks whether a single chromosome drives the pooled result.
- **Reset controls.** Shift window starts by 512 positions or use 8,192-base windows for the large
  model. For the context tables exclude positions up to the first internal reset since both passes
  have identical histories. Group codes 0, 1 and 2 denote outside repeats, inside repeats and all
  eligible bases. A longer reset period alone changes the frequency of resets. Use the paired cost
  at positions 1,025–8,192 to check whether older state helps on average.

The combined `review.md` links the timing plots, memory trace, paired analysis, controls and tables.
These tests characterize the released checkpoints. They do not estimate seed variability or attribute
a change in accuracy to routing alone.
