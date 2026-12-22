"""Build a Section 5.4 draft from both completed chr14 analyses."""

import argparse
import csv
import json
from pathlib import Path


def rows(folder, table):
    with (folder / f"table_{table}.csv").open() as f:
        return list(csv.DictReader(f))


def report(root):
    runs = [root / f"hg38_{size}" for size in ("small", "large")]
    small, large = [json.loads((run / "meta.json").read_text()) for run in runs]
    for key in ("chrom", "length", "test_bases", "scored_bases", "merged_intervals", "window", "cpu"):
        if small[key] != large[key]:
            raise ValueError(f"Runs differ in {key}")
    if large["chrom"] != "chr14" or large["length"] != 107_043_718 or large["test_bases"] != 86_442_732:
        raise ValueError("Expected full Basenji chr14 runs")
    lines = []
    for run, meta in zip(runs, (small, large)):
        if meta["portable_build"] or meta["model"] != run.name:
            raise ValueError(f"Expected a native benchmark for {run.name}")
        reset, carried = [float(r["test_bits_per_base"]) for r in rows(run, "bits")]
        lines.append(
            f"| {run.name.removeprefix('hg38_')} | {meta['latency']['median_us']:.3f} | "
            f"{meta['test_stream']['seconds']:.2f} | {meta['full_stream']['seconds']:.2f} | "
            f"{reset:.5f} | {carried:.5f} |"
        )
    costs = rows(runs[1], "reset_ranges")[1:]
    context = ", ".join(f"{float(r['bits']):+.4f} at {r['context']} bases" for r in costs)
    projected = {r["model"]: r["duration"] for r in rows(runs[1], "wallclock") if r["scope"] == "chr14"}
    return f"""## 5.4 Streaming a held-out human chromosome

We streamed all {large["length"]:,} bases of human chromosome 14 through the 8-bit kernel on one
{large["cpu"]} thread. All 753 Basenji intervals on this chromosome belong to the test split.
Merging overlaps gives {large["test_bases"]:,} unique test bases. The large model took
{large["full_stream"]["seconds"] / 60:.2f} minutes for the uninterrupted chromosome. At the published
single-step latencies, the same length would take approximately {projected["GRU"]} for the large GRU
and {projected["HyenaDNA (streaming)"]} for streaming HyenaDNA (Table 8 and Section L).
Scoring whole windows offline with HyenaDNA has a projected time of {projected["HyenaDNA (offline)"]}.

| Yggdrasil | Median µs/base | Test union (s) | Full chr14 (s) | Reset bits/base | Carried bits/base |
|---|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

Both durations measure next-base inference at batch one, excluding file I/O. The test union pass concatenates
the merged intervals. For accuracy we instead traverse the whole chromosome and evaluate the same
{large["scored_bases"]:,} ACGT targets in both passes, excluding the first input of each merged interval.
We compare continuous state with resets every {large["window"]:,} inputs within each interval.
For the large model, the mean cost of a reset in bits per base depended on context since reset.
We measured {context}. In a separate evaluation on the full hg38 split (253.9 million targets, Table 14),
the large model scored 1.563 bits per base in 8-bit streaming mode and 1.560 in floating point.

![Large model surprisal and reset cost](hg38_large/fig_main.png)

The grey trace shows per-base surprisal and the black line its 50-base moving mean. The tracks below show
RepeatMasker, CpG islands and 100-way phyloP (25-base moving mean). The selection rule uses annotation
diversity and conservation alone among candidate regions with at least 90% ACGT. Error bars show 95% bootstrap intervals over 10 kb
blocks. The reset curve compares paired predictions at each position in the window.

On the eight Genomic Benchmarks tasks, Yggdrasil averaged 86.0% accuracy at matched active parameters
(Section M, Table 18).
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    (root / "section_5_4.md").write_text(report(root))
