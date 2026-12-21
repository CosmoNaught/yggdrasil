# Whole-chromosome streaming

Streams a whole held-out hg38 chromosome base by base through the timed 8-bit Yggdrasil kernel on one CPU core.
It records per-base bits with the state carried from the first base to the last, and with the paper's reset every
1,024 bases. It then reports:

- held-out bits, reset vs carried;
- how many bases back the state still helps (the reset-gap curve);
- bits by RepeatMasker class, CpG islands and phyloP decile;
- the measured wall clock for the chromosome, next to every baseline extrapolated from Table 8 and Section L.

The kernel is `cpu/ygg.cpp`, included unchanged by `ygg_stream.cpp`. The bits and timings come from the code the
paper times.

## Quick start

```bash
# One held-out chromosome (needs `python -m tasks.prepare hg38` done; downloads ~170 MB once; numpy, pandas, matplotlib)
./prep_real.sh chr14                          # -> real/
./run_real.sh chr14 ../results/hg38_large.npz # -> results_chr14_hg38_large/

python -m pytest chrom_streaming -q           # interval merging; kernel bits == kernel `score` (paper bits)
```

`run_real.sh` builds the kernel and exports the checkpoint with `cpu/export.py` (table mode, as Tables 8 and 14).
It then runs the three steps below. Without AVX-512 VNNI it builds the portable SIMDe kernel. That build gives the
same bits but not paper timings.

## Steps

| Step | Script | Output |
|---|---|---|
| Inputs | `prep_real.sh <chrom>` | `real/`: chromosome FASTA from the repo's Basenji file, split BED, RepeatMasker / CpG BED, per-base phyloP `.npy` |
| Stream | `score_stream.py` | `bits_stream.npy` (state carried), `bits_reset.npy` (reset every 1,024 bases of each merged test interval), `meta.json` (wall clock of the full pass) |
| Latency | `time_step.py` | `timing.json`: Section J protocol (one pinned core, batch 1, 10k warm-up, median of 5 × 2,000 steps), through `ygg time` |
| Analysis | `analyze.py` | `summary.md`, five CSV tables, `fig_main` (4 panels) plus the panels as separate files |

Reset convention (the paper's, from `tasks.text.windows`): a reset before `x[t]` zeroes the state before `x[t]` is
consumed. `x[t]` itself is still scored from the old state. Bits are read only at held-out test positions. Bases
before them (in this chromosome, the gaps between test intervals) are context only.

`--folds` is optional. Without it, every base counts as test, which is the setting for a held-out species such as
a mouse chromosome.

## Findings that change the plan

1. **chr21 cannot be used: every chr21 interval in the Basenji split is training data.** chr14 is the opposite:
   all 753 of its intervals are test, merged to about 86 Mb over 19.7–106.7 Mb. Streaming chr14 is a held-out
   chromosome the model never saw. `prep_real.sh` prints the per-chromosome table.
2. **Basenji test intervals overlap.** On chr14, 98.7 Mb of intervals cover about 86 Mb of unique sequence. The
   paper's "253.9M test bases" therefore count some bases more than once. The pipeline merges intervals, so each
   base is scored once.
3. The 1.567 reset / 1.563 stream numbers of Table 14 are over the whole test split. A single chromosome will
   differ. For the sanity check, run `pytest`: the kernel's windowed `score` must equal `bits` here to 1e-5.

## First real result: chr14, `hg38_small`, SIMDe build on a laptop (2026-12-10)

Run: `results_chr14_hg38_small/`. The bits are exact kernel bits. The times are from a portable build, not paper
timings.

- **Held-out bits**: 1.6462 with resets, 1.6417 with the state carried, over 86.4M bases. The paper's
  genome-wide figure for this model is 1.625 (8-bit, reset).
- **Stable state**: 107M steps with no reset and no drift. The stream pass beats the reset pass.
- **Context horizon of about 100 bases**: resetting costs 0.21 bits/base over the first 16 bases, 0.013 over bases
  17–128, and nothing after 128 (−0.0003). This small model's state carries about 100 bases of useful context, far
  below the 1,024-base window. Run the large model before claiming "uses context beyond its training window".
- **Annotation**: SINE 0.93, simple repeats 1.26, LINE 1.48, background 1.89, CpG islands 1.84 bits/base. Repeats
  are predictable, and some Alu copies are close to 0 bits on a chromosome the model never trained on.
- **Conservation**: U-shaped. The most conserved decile is the least predictable (1.88). ρ = 0.09 overall and
  −0.01 without repeats, so the trend comes mostly from repeats.
- **Speed**: 26.4 min for chr14 at 14.8 µs/base end to end, and 12.2 µs/base under the Section J protocol, on a
  laptop without AVX-512.

## What goes into the paper

- **Table**: the time to stream chr14, the 253.9 Mb test split and the genome on one core for each model
  (`table_wallclock.csv`). The Yggdrasil row is measured; the baselines are latency × length. Below it, held-out
  bits for reset vs stream (`table_bits.csv`).
- **Figure** (`fig_main`): (a) the surprisal track with RepeatMasker, CpG islands and phyloP; (b) bits by
  annotation; (c) bits by phyloP decile; (d) bits lost by resetting, against bases of context.
- **Text**: one paragraph for Section 5.4. Move Genomic Benchmarks (Table 2) to the appendix and keep one sentence
  with the 86.0% in the main text, since reviewers will look for it.

## Caveats

- Expect repeats to score low and CpG islands high, because CpG is depleted genome-wide, so CpG-rich sequence is
  surprising. The phyloP trend can go either way, and repeats drive much of it, so report ρ without repeats too.
  Describe what you see rather than a mechanism.
- Only the measured Yggdrasil row is a wall clock. Baseline rows are extrapolated. Offline HyenaDNA (8.3 µs/base)
  is a fair option for a chromosome already on disk, so the case for streaming as *necessary* needs a live-read
  experiment.
