"""Summarise independent launches and their position traces. Times exclude model and file I/O."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import md_table, plt, save


def summarize(root):
    meta = json.loads((root / "meta.json").read_text())
    runs = [json.loads(line) for line in (root / "passes.jsonl").read_text().splitlines()]
    results = []
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.1), sharey="row", sharex="col", layout="constrained")
    for i, size in enumerate(("small", "large")):
        for j, scope in enumerate(("test", "full")):
            group = [r for r in runs if r["size"] == size and r["scope"] == scope]
            if sorted(r["round"] for r in group) != list(range(1, meta["rounds"] + 1)):
                raise ValueError(f"Incomplete or duplicate measurements of {size} {scope}")
            traces = []
            for run in group:
                trace = pd.read_csv(root / run["trace"])
                if run["core"] != meta["core"] or trace.end.iloc[-1] != run["tokens"]:
                    raise ValueError("Wrong core or length")
                traces.append(trace.ns_per_token.to_numpy() / 1000)
            us = np.stack(traces)
            x = (trace.start + trace.end).to_numpy() / 2e6
            times = [r["seconds"] for r in group]
            first, last = us[:, :10].mean(1), us[:, -11:-1].mean(1)
            results.append(
                {
                    "size": size,
                    "input": scope,
                    "passes": len(group),
                    "median_s": np.median(times),
                    "min_s": min(times),
                    "max_s": max(times),
                    "median_us": np.median([r["mean_us"] for r in group]),
                    "first_10Mb_us": np.median(first),
                    "last_10_full_blocks_us": np.median(last),
                }
            )
            ax = axes[i, j]
            for a, b, n in zip(trace.start, trace.end, run["ambiguous"]):
                if n > (b - a) / 2:
                    ax.axvspan(a / 1e6, b / 1e6, color="#ebdfca", lw=0)
            color = ("#176174", "#ac462b")[i]
            ax.fill_between(x, us.min(0), us.max(0), color=color, alpha=0.20, lw=0)
            ax.plot(x, np.median(us, axis=0), color=color, lw=1)
            ax.set_xlim(0, trace.end.iloc[-1] / 1e6)
            ax.set_ylim(bottom=0)
            if j == 0:
                ax.set_ylabel(f"{size.title()} (µs/base)")
            if i == 0:
                ax.set_title(("Merged test intervals", "Entire chromosome 14")[j], loc="left", weight="bold")
            else:
                ax.set_xlabel("Inputs processed (millions)")
    save(fig, root, "fig_throughput")
    table = pd.DataFrame(results)
    table.to_csv(root / "durations.csv", index=False)
    text = f"""# One-thread chr14 timings

{meta["rounds"]} fresh passes per model and workload on {meta["cpu"]}, CPU {meta["core"]} of {meta["node"]}.
The reported range is the observed minimum to maximum. Each pass starts with zero state.
Median µs/base is the median of whole-pass means. For a check on cost late in the stream,
compare the first and last ten complete million-input blocks on the merged test intervals.
The full chromosome has a long initial ambiguous region. Position and sequence content both change.

{md_table(table, 4)}

![Time by input position](fig_throughput.png)

Lines show median µs/base by million-input segment. Bands show the range across passes.
Tan shading marks segments with more than half ambiguous inputs. The last segment is partial.
These measurements cover the inference loop alone. All inputs are buffered before timing.
"""
    (root / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root / "timings")
