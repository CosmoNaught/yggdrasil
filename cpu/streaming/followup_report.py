"""Summarize the follow-up runs after all arrays have completed successfully."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .analyze import md_table, plt, save


def report(root):
    timings = pd.read_csv(root / "timings/durations.csv")
    stats = pd.read_csv(root / "replication/paired.csv", index_col="metric")
    omits = pd.read_csv(root / "replication/leave_one_out.csv")
    by_chrom = pd.read_csv(root / "replication/chromosomes.csv")
    other = by_chrom[by_chrom.chrom != "chr14"]
    if len(other) != 18 or len(omits) != 18:
        raise ValueError("Missing held-out chromosomes")
    memory = []
    fig, ax = plt.subplots(figsize=(5.4, 2.4), layout="constrained")
    for size, color in [("small", "#176174"), ("large", "#ac462b")]:
        m = json.loads((root / f"memory/{size}.json").read_text())
        if m["inputs"] != 107043718 or m["identical_finite_targets"] != 90568149:
            raise ValueError("Incomplete online verification")
        trace = pd.read_csv(root / f"memory/{size}.csv")
        ax.plot(trace.tokens / 1e6, trace.rss_kib / 1024, label=size.title(), color=color, lw=1.6)
        memory.append(
            {
                "model": size,
                "1 Mb (MiB)": m["rss_first_million_mib"],
                "107 Mb (MiB)": m["rss_final_mib"],
                "Peak (MiB)": m["peak_mib"],
            }
        )
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Inputs processed (millions)")
    ax.set_ylabel("Resident memory (MiB)")
    ax.legend(frameon=False, loc="center right")
    save(fig, root, "fig_memory")

    def ci(metric, scale=1):
        value, low, high = stats.loc[metric, ["estimate", "low", "high"]] * scale
        if scale == 100:
            return f"{value:.2f}% ({low:.2f}–{high:.2f}%)"
        return f"{value:.6f} ({low:.6f} to {high:.6f})"

    table = timings[["size", "input", "passes", "median_s", "min_s", "max_s", "median_us"]]
    late = pd.read_csv(root / "replication/context.csv")
    late = late[(late.condition == "long") & (late.group == 2) & (late.lo > 1024)]
    text = f"""# Streaming follow-up

## Repeated single-thread inference on chromosome 14

{md_table(table, 3)}

The test workload concatenates 86.4 million unique test positions. Full chr14 contains
107.0 million inputs, including 16.5 million ambiguous bases. Times exclude file I/O.
The range is the observed minimum and maximum on a single reserved node.
[Position traces](timings/fig_throughput.pdf) · [Pass details](timings/summary.md)

## Online scoring

{md_table(pd.DataFrame(memory), 2)}

The separate streaming scorer reads tokens from a pipe and emits one float per input.
All 90,568,149 finite reference targets matched exactly for each model. Memory includes weights and
the scorer's buffers. It excludes the Python feeder and saved output. [Memory trace](fig_memory.pdf)

## Replication outside chr14

The same checkpoints were evaluated on {int(other.targets.sum()):,} distinct ACGT targets in test regions of 18 other chromosomes.
State starts at zero at every merged interval boundary. These are held-out regions within the same
genome and benchmark. They also contributed to the earlier aggregate Table 14 evaluation.

The mean reduction from small to large was {ci("scaling_inside")} bits/base on repeats and
{ci("scaling_outside")} outside repeats. The paired difference between these gains was
{ci("scaling_contrast")} bits/base. It was positive on {int((other.scaling_contrast > 0).sum())} of 18 chromosomes.
Repeats covered {100 * stats.loc["repeat_fraction", "estimate"]:.2f}% of targets and accounted for
{ci("scaling_share", 100)} of net savings. Leaving out one chromosome at a time gave shares from
{100 * omits.scaling_share.min():.2f}% to {100 * omits.scaling_share.max():.2f}%.

For large, the mean reset cost was {ci("carry_all")} bits/base with resets every 1,024 inputs
and {ci("shifted_all")} with boundaries shifted by 512 inputs. The cost at an 8,192-input reset
period was {ci("long_all")}. The following paired differences specifically cover predictions
with more than 1,024 inputs since the last internal reset in that longer-window experiment.

{md_table(late[["lo", "hi", "targets", "estimate", "low", "high"]], 6)}

Parentheses give 95% paired block-bootstrap intervals within these regions. They do not measure
training-seed uncertainty. A positive reset cost favors carried state. This comparison cannot isolate
routing as a cause of an improvement or identify an exact memory limit.

[Paired figure](replication/fig_paired.pdf) · [Per-chromosome estimates](replication/chromosomes.csv) · [All controls](replication/summary.md)
"""
    (root / "review.md").write_text(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    report(ap.parse_args().root)
